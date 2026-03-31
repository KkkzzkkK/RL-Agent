"""
检索质量评估器
衡量 RAG 检索管线的效果，产出 Hit Rate、MRR、意图准确率等指标

指标说明：
  - Hit Rate@K：期望文档是否出现在 Top-K 检索结果中
  - MRR（Mean Reciprocal Rank）：期望文档排名的倒数均值
  - Intent Accuracy：意图路由判断准确率
"""
from typing import List, Dict, Optional
from dataclasses import dataclass, field, asdict
from loguru import logger


@dataclass
class RetrievalEvalResult:
    """单题的检索评估结果"""
    question_id: int
    question: str
    expected_sources: List[str]
    retrieved_sources: List[str]
    expected_intent: str
    actual_intent: str
    hit: bool                    # 是否命中期望文档
    reciprocal_rank: float       # 命中的最高排名的倒数（0 = 未命中）
    intent_correct: bool         # 意图路由是否正确


@dataclass
class RetrievalMetrics:
    """检索整体指标"""
    total_questions: int = 0
    hit_rate: float = 0.0       # 命中率
    mrr: float = 0.0            # Mean Reciprocal Rank
    intent_accuracy: float = 0.0  # 意图准确率
    # 分类别指标
    product_qa_hit_rate: float = 0.0
    product_qa_mrr: float = 0.0
    general_cs_intent_accuracy: float = 0.0
    details: List[Dict] = field(default_factory=list)


class RetrievalEvaluator:
    """
    检索质量评估器

    对每道评测题调用 RAG Pipeline 的 retrieve() 方法，
    比对检索结果 vs 期望来源，计算各项检索指标。
    """

    def evaluate_single(
        self,
        question_id: int,
        question: str,
        retrieval_result: Dict,
        expected_sources: List[str],
        expected_intent: str,
    ) -> RetrievalEvalResult:
        """
        评估单题的检索质量

        Args:
            question_id: 题目 ID
            question: 用户问题
            retrieval_result: pipeline.retrieve() 的返回值
            expected_sources: 期望命中的手册名关键词列表
            expected_intent: 期望的意图分类

        Returns:
            RetrievalEvalResult 评估结果
        """
        actual_intent = retrieval_result.get("intent", "unknown")
        results = retrieval_result.get("results", [])

        # 提取检索到的手册来源
        retrieved_sources = []
        for r in results:
            source = r.chunk.manual_name if hasattr(r, 'chunk') else ""
            retrieved_sources.append(source)

        # 计算 Hit（期望关键词是否出现在检索到的文档来源中）
        hit = False
        reciprocal_rank = 0.0

        if expected_sources:
            for rank, source in enumerate(retrieved_sources):
                for expected_kw in expected_sources:
                    if expected_kw.lower() in source.lower():
                        if not hit:
                            reciprocal_rank = 1.0 / (rank + 1)
                        hit = True
                        break
                if hit and reciprocal_rank > 0:
                    break  # 只取第一次命中的排名
        else:
            # 通用客服问题没有期望文档，跳过 hit 计算
            hit = True
            reciprocal_rank = 1.0

        intent_correct = (actual_intent == expected_intent)

        return RetrievalEvalResult(
            question_id=question_id,
            question=question,
            expected_sources=expected_sources,
            retrieved_sources=retrieved_sources[:5],  # 只保留 Top-5
            expected_intent=expected_intent,
            actual_intent=actual_intent,
            hit=hit,
            reciprocal_rank=reciprocal_rank,
            intent_correct=intent_correct,
        )

    def compute_metrics(
        self, results: List[RetrievalEvalResult]
    ) -> RetrievalMetrics:
        """
        汇总计算检索指标

        Args:
            results: 所有题目的检索评估结果

        Returns:
            RetrievalMetrics 汇总指标
        """
        if not results:
            return RetrievalMetrics()

        total = len(results)
        hits = sum(1 for r in results if r.hit)
        mrr_sum = sum(r.reciprocal_rank for r in results)
        intent_correct = sum(1 for r in results if r.intent_correct)

        # 分类别统计
        product_qa = [r for r in results if r.expected_intent == "product_qa"]
        general_cs = [r for r in results if r.expected_intent == "general_cs"]

        pq_hit_rate = (sum(1 for r in product_qa if r.hit) / len(product_qa)
                       if product_qa else 0.0)
        pq_mrr = (sum(r.reciprocal_rank for r in product_qa) / len(product_qa)
                   if product_qa else 0.0)
        gc_intent_acc = (sum(1 for r in general_cs if r.intent_correct) / len(general_cs)
                         if general_cs else 0.0)

        return RetrievalMetrics(
            total_questions=total,
            hit_rate=hits / total,
            mrr=mrr_sum / total,
            intent_accuracy=intent_correct / total,
            product_qa_hit_rate=pq_hit_rate,
            product_qa_mrr=pq_mrr,
            general_cs_intent_accuracy=gc_intent_acc,
            details=[asdict(r) for r in results],
        )
