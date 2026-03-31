
"""RAG + 知识图谱 评测主脚本
一键运行全部评测：加载数据 → 调用 RAG/图谱 → LLM Judge 评分 → 检索指标 → 生成报告

支持三种意图类型：
- product_qa: 产品使用问题 → RAG检索
- knowledge_graph: 售后规则问题 → 知识图谱推理
- general_cs: 通用客服问题 → 基础 LLM

使用方法：
    python -m src.evaluation.run_eval                      # 全量评测
    python -m src.evaluation.run_eval --quick               # 快速评测 (6 题)
    python -m src.evaluation.run_eval --tag "baseline"       # 打标签
    python -m src.evaluation.run_eval --compare baseline v2  # A/B 对比
    python -m src.evaluation.run_eval --report baseline       # 查看历史报告
"""
import sys
import json
import argparse
import time
from pathlib import Path
from dataclasses import asdict
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import PROJECT_ROOT, OUTPUT_DIR, ensure_dirs
from src.evaluation.llm_judge import LLMJudge
from src.evaluation.retrieval_eval import RetrievalEvaluator
from src.evaluation.report import (
    generate_report, save_eval_result, load_eval_result
)


EVAL_DATASET_PATH = PROJECT_ROOT / "eval_dataset.json"
EVAL_OUTPUT_DIR = OUTPUT_DIR / "eval_results"


def load_eval_dataset(path: Path, quick: bool = False) -> list:
    """
    加载评测数据集

    Args:
        path: 数据集路径
        quick: 是否快速模式（只取 6 题）

    Returns:
        评测题目列表
    """
    with open(path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if quick:
        # 快速模式：取 2 道知识图谱 + 2 道产品问答 + 2 道通用客服
        kg = [q for q in dataset if q.get("category") == "knowledge_graph"][:2]
        pq = [q for q in dataset if q.get("category") == "product_qa"][:2]
        cs = [q for q in dataset if q.get("category") == "general_cs"][:2]
        dataset = kg + pq + cs

    # 统计各类别数量
    categories = {}
    for item in dataset:
        cat = item.get("category", "product_qa")
        categories[cat] = categories.get(cat, 0) + 1
    
    logger.info(f"加载评测数据集: {len(dataset)} 道题")
    logger.info(f"  分类统计: {categories}")
    return dataset


def run_evaluation(
    dataset: list,
    tag: str = "default",
    skip_judge: bool = False,
):
    """
    执行完整评测流程

    Args:
        dataset: 评测题目列表
        tag: 评测标签
        skip_judge: 是否跳过 LLM Judge 评分（只评估检索）
    """
    from src.rag.pipeline import get_rag_pipeline

    logger.info(f"\n{'='*50}")
    logger.info(f"🚀 开始评测 [tag: {tag}] | {len(dataset)} 道题")
    logger.info(f"{'='*50}\n")

    ensure_dirs()
    EVAL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 初始化组件
    pipeline = get_rag_pipeline()
    retrieval_evaluator = RetrievalEvaluator()
    judge = LLMJudge(cache_dir=EVAL_OUTPUT_DIR / "cache") if not skip_judge else None

    # ===== 逐题评测 =====
    answer_items = []       # 用于 LLM Judge 评分
    retrieval_results = []  # 用于检索评估

    start_time = time.time()

    for i, item in enumerate(tqdm(dataset, desc="评测进度")):
        qid = item["id"]
        question = item["question"]
        category = item.get("category", "product_qa")
        expected_sources = item.get("expected_sources", [])
        expected_intent = item.get("expected_intent", "product_qa")

        try:
            # 1. 检索评估
            retrieval = pipeline.retrieve(question)
            ret_eval = retrieval_evaluator.evaluate_single(
                question_id=qid,
                question=question,
                retrieval_result=retrieval,
                expected_sources=expected_sources,
                expected_intent=expected_intent,
            )
            retrieval_results.append(ret_eval)

            logger.info(
                f"  [ID {qid}] 检索: hit={'✅' if ret_eval.hit else '❌'} | "
                f"RR={ret_eval.reciprocal_rank:.2f} | "
                f"意图={'✅' if ret_eval.intent_correct else '❌'} "
                f"({ret_eval.actual_intent})"
            )

            # 2. 回答生成
            result = pipeline.answer(question)
            answer_text = result["answer"]
            images = result.get("images", [])

            answer_items.append({
                "question_id": qid,
                "question": question,
                "answer": answer_text,
                "images": images,
                "category": category,
            })

            logger.info(
                f"          回答: {len(answer_text)} 字 | "
                f"图片: {len(images)} 张"
            )

        except Exception as e:
            logger.error(f"  [ID {qid}] 处理失败: {e}")
            answer_items.append({
                "question_id": qid,
                "question": question,
                "answer": f"处理失败: {str(e)}",
                "images": [],
                "category": category,
            })

    elapsed = time.time() - start_time
    logger.info(f"\n回答生成完成，耗时 {elapsed:.1f}s")

    # ===== 检索指标计算 =====
    retrieval_metrics = retrieval_evaluator.compute_metrics(retrieval_results)
    logger.info(f"检索指标: Hit Rate={retrieval_metrics.hit_rate:.2%}, "
                f"MRR={retrieval_metrics.mrr:.4f}, "
                f"Intent Acc={retrieval_metrics.intent_accuracy:.2%}")

    # ===== LLM Judge 评分 =====
    judge_results_data = []
    if judge and answer_items:
        logger.info(f"\n开始 LLM Judge 评分 ({len(answer_items)} 题)...")
        judge_results = judge.judge_batch(answer_items)
        judge_results_data = [asdict(r) for r in judge_results]

        valid_scores = [r.score for r in judge_results if r.score > 0]
        if valid_scores:
            avg = sum(valid_scores) / len(valid_scores)
            logger.info(f"LLM Judge 平均分: {avg:.2f} / 5.0")

    # ===== 汇总结果 =====
    eval_result = {
        "tag": tag,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_questions": len(dataset),
        "elapsed_seconds": round(elapsed, 1),
        "judge_results": judge_results_data,
        "retrieval_metrics": asdict(retrieval_metrics),
    }
    # 移除 details 中的冗余数据以减小文件体积
    if "details" in eval_result["retrieval_metrics"]:
        del eval_result["retrieval_metrics"]["details"]

    # 保存结果
    save_eval_result(eval_result, tag, EVAL_OUTPUT_DIR)

    # 生成报告
    report = generate_report(eval_result, tag)
    logger.info(report)

    return eval_result


def compare_evaluations(tag_a: str, tag_b: str):
    """
    对比两次评测结果

    Args:
        tag_a: 基线版本标签
        tag_b: 新版本标签
    """
    result_a = load_eval_result(tag_a, EVAL_OUTPUT_DIR)
    result_b = load_eval_result(tag_b, EVAL_OUTPUT_DIR)

    if not result_a:
        logger.error(f"未找到评测结果: {tag_a}")
        return
    if not result_b:
        logger.error(f"未找到评测结果: {tag_b}")
        return

    report = generate_report(result_b, tag_b, compare_with=result_a)
    logger.info(report)

    logger.info(f"对比: [{tag_a}] vs [{tag_b}]")


def show_report(tag: str):
    """显示历史评测报告"""
    result = load_eval_result(tag, EVAL_OUTPUT_DIR)
    if not result:
        logger.error(f"未找到评测结果: {tag}")
        return
    report = generate_report(result, tag)
    logger.info(report)


def main():
    parser = argparse.ArgumentParser(description="RAG 评测工具")
    parser.add_argument("--tag", type=str, default="default",
                        help="评测标签（用于 A/B 对比）")
    parser.add_argument("--quick", action="store_true",
                        help="快速模式（仅 5 题）")
    parser.add_argument("--skip-judge", action="store_true",
                        help="跳过 LLM Judge 评分（只评估检索）")
    parser.add_argument("--compare", nargs=2, metavar=("TAG_A", "TAG_B"),
                        help="对比两次评测结果")
    parser.add_argument("--report", type=str, default=None,
                        help="查看历史评测报告")
    args = parser.parse_args()

    if args.compare:
        compare_evaluations(args.compare[0], args.compare[1])
        return

    if args.report:
        show_report(args.report)
        return

    # 加载评测数据集
    if not EVAL_DATASET_PATH.exists():
        logger.error(f"评测数据集不存在: {EVAL_DATASET_PATH}")
        logger.error("请先创建 eval_dataset.json")
        return

    dataset = load_eval_dataset(EVAL_DATASET_PATH, quick=args.quick)

    # 执行评测
    run_evaluation(
        dataset=dataset,
        tag=args.tag,
        skip_judge=args.skip_judge,
    )

    logger.info("\n🎉 评测完成！")
    logger.info(f"结果文件: {EVAL_OUTPUT_DIR / f'eval_{args.tag}.json'}")
    logger.info(f"\n后续操作:")
    logger.info(f"  查看报告:   python -m src.evaluation.run_eval --report {args.tag}")
    logger.info(f"  A/B 对比:   python -m src.evaluation.run_eval --compare {args.tag} <新标签>")


if __name__ == "__main__":
    main()
