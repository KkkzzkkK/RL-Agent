"""
评测报告生成器
将评测结果格式化为可读的报告，支持 A/B 对比

输出内容：
  - 总体平均分 + 各类别平均分
  - 检索 Hit Rate / MRR / 意图准确率
  - 低分题目诊断
  - A/B 对比表（两次评测结果的逐维度对比）
"""
import json
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import asdict
from loguru import logger


def generate_report(
    eval_result: Dict,
    tag: str = "default",
    compare_with: Optional[Dict] = None,
) -> str:
    """
    生成评测报告

    Args:
        eval_result: 评测结果字典，包含 judge_results 和 retrieval_metrics
        tag: 评测标签
        compare_with: 可选，用于 A/B 对比的另一次评测结果

    Returns:
        格式化的报告字符串
    """
    lines = []

    # ===== 标题 =====
    lines.append(f"\n{'='*60}")
    lines.append(f"📊 RAG 评测报告 [tag: {tag}]")
    lines.append(f"{'='*60}")

    # ===== 回答质量评分 =====
    judge_results = eval_result.get("judge_results", [])
    if judge_results:
        scores = [r["score"] for r in judge_results if r["score"] > 0]
        avg_score = sum(scores) / len(scores) if scores else 0

        # 分类别
        pq_scores = [r["score"] for r in judge_results
                     if r["category"] == "product_qa" and r["score"] > 0]
        cs_scores = [r["score"] for r in judge_results
                     if r["category"] == "general_cs" and r["score"] > 0]

        pq_avg = sum(pq_scores) / len(pq_scores) if pq_scores else 0
        cs_avg = sum(cs_scores) / len(cs_scores) if cs_scores else 0

        lines.append(f"\n📝 回答质量评分（LLM Judge，1-5 分）")
        lines.append(f"{'—'*45}")

        def _fmt_delta(current: float, key_path: str) -> str:
            """格式化差值"""
            if not compare_with:
                return ""
            old_results = compare_with.get("judge_results", [])
            if not old_results:
                return ""
            old_scores = [r["score"] for r in old_results if r["score"] > 0]
            if key_path == "avg":
                old_val = sum(old_scores) / len(old_scores) if old_scores else 0
            elif key_path == "product_qa":
                old = [r["score"] for r in old_results
                       if r["category"] == "product_qa" and r["score"] > 0]
                old_val = sum(old) / len(old) if old else 0
            elif key_path == "general_cs":
                old = [r["score"] for r in old_results
                       if r["category"] == "general_cs" and r["score"] > 0]
                old_val = sum(old) / len(old) if old else 0
            else:
                return ""
            delta = current - old_val
            if delta > 0:
                return f"  ↑ +{delta:.2f}"
            elif delta < 0:
                return f"  ↓ {delta:.2f}"
            return "  → 持平"

        lines.append(f"  总体平均分:   {avg_score:.2f} / 5.0 ({len(scores)} 题)"
                     f"{_fmt_delta(avg_score, 'avg')}")
        lines.append(f"  产品问答分:   {pq_avg:.2f} / 5.0 ({len(pq_scores)} 题)"
                     f"{_fmt_delta(pq_avg, 'product_qa')}")
        lines.append(f"  通用客服分:   {cs_avg:.2f} / 5.0 ({len(cs_scores)} 题)"
                     f"{_fmt_delta(cs_avg, 'general_cs')}")

        # 分数分布
        dist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        for s in scores:
            dist[s] = dist.get(s, 0) + 1
        lines.append(f"\n  分数分布:")
        for s in range(5, 0, -1):
            bar = "█" * dist[s] + "░" * (max(len(scores) - dist[s], 0)
                                          if len(scores) <= 30 else 0)
            pct = dist[s] / len(scores) * 100 if scores else 0
            lines.append(f"    {s} 分: {'█' * dist[s]}  {dist[s]} 题 ({pct:.0f}%)")

    # ===== 检索质量 =====
    retrieval = eval_result.get("retrieval_metrics", {})
    if retrieval:
        lines.append(f"\n🔍 检索质量指标")
        lines.append(f"{'—'*45}")

        def _fmt_retrieval_delta(current: float, key: str) -> str:
            if not compare_with:
                return ""
            old = compare_with.get("retrieval_metrics", {})
            old_val = old.get(key, 0)
            delta = current - old_val
            if delta > 0:
                return f"  ↑ +{delta:.2f}"
            elif delta < 0:
                return f"  ↓ {delta:.2f}"
            return "  → 持平"

        hr = retrieval.get("hit_rate", 0)
        mrr = retrieval.get("mrr", 0)
        ia = retrieval.get("intent_accuracy", 0)
        pq_hr = retrieval.get("product_qa_hit_rate", 0)
        pq_mrr = retrieval.get("product_qa_mrr", 0)

        lines.append(f"  检索命中率 (Hit Rate):    {hr:.2%}"
                     f"{_fmt_retrieval_delta(hr, 'hit_rate')}")
        lines.append(f"  平均排名倒数 (MRR):       {mrr:.4f}"
                     f"{_fmt_retrieval_delta(mrr, 'mrr')}")
        lines.append(f"  意图路由准确率:            {ia:.2%}"
                     f"{_fmt_retrieval_delta(ia, 'intent_accuracy')}")
        lines.append(f"  产品问答命中率:            {pq_hr:.2%}")
        lines.append(f"  产品问答 MRR:              {pq_mrr:.4f}")

    # ===== 低分题目诊断 =====
    if judge_results:
        low_score_items = [r for r in judge_results
                           if 0 < r["score"] <= 2]
        if low_score_items:
            lines.append(f"\n⚠️  低分题目诊断（≤2 分，需重点优化）")
            lines.append(f"{'—'*45}")
            for item in low_score_items:
                lines.append(
                    f"  [ID {item['question_id']}] {item['score']}分 | "
                    f"{item['question'][:40]}..."
                )
                lines.append(f"    原因: {item['reasoning']}")

    # ===== 简历亮点建议 =====
    if judge_results and compare_with:
        old_scores = [r["score"] for r in compare_with.get("judge_results", [])
                      if r["score"] > 0]
        new_scores = [r["score"] for r in judge_results if r["score"] > 0]
        if old_scores and new_scores:
            old_avg = sum(old_scores) / len(old_scores)
            new_avg = sum(new_scores) / len(new_scores)
            delta = new_avg - old_avg
            pct = (delta / old_avg * 100) if old_avg > 0 else 0

            lines.append(f"\n🎯 简历数据建议")
            lines.append(f"{'—'*45}")
            if delta > 0:
                lines.append(
                    f"  \u2705 优化 RAG 检索管线后，回答质量评分从 "
                    f"{old_avg:.2f} 提升至 {new_avg:.2f}，提升幅度 {pct:.1f}%"
                )
            else:
                lines.append(
                    f"  ⚠️  当前版本评分 ({new_avg:.2f}) 未超过对比版本 "
                    f"({old_avg:.2f})，建议继续优化"
                )

    lines.append(f"\n{'='*60}\n")

    return "\n".join(lines)


def save_eval_result(
    eval_result: Dict,
    tag: str,
    output_dir: Path,
):
    """
    保存评测结果到文件

    Args:
        eval_result: 评测结果
        tag: 评测标签
        output_dir: 输出目录
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"eval_{tag}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(eval_result, f, ensure_ascii=False, indent=2)

    logger.info(f"评测结果已保存: {output_file}")


def load_eval_result(tag: str, output_dir: Path) -> Optional[Dict]:
    """
    加载历史评测结果

    Args:
        tag: 评测标签
        output_dir: 输出目录

    Returns:
        评测结果字典，不存在则返回 None
    """
    result_file = output_dir / f"eval_{tag}.json"
    if not result_file.exists():
        logger.error(f"评测结果不存在: {result_file}")
        return None

    with open(result_file, "r", encoding="utf-8") as f:
        return json.load(f)
