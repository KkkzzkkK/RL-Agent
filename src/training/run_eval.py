"""
端到端评测脚本

对比 Base / SFT / DPO 模型在评测集上的表现
输出 Grounding、Hallucination Rate、Tool Selection、LLM Judge 等指标

使用方法：
    # 评测单个模型
    python -m src.training.run_eval --model-path models/finetuned/sft

    # 对比多个模型
    python -m src.training.run_eval --compare

    # 仅评测 reward 分数（不需要模型推理）
    python -m src.training.run_eval --eval-rewards --answers output/submission.csv
"""
import json
import sys
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@dataclass
class EvalResult:
    """评测结果"""
    model_name: str
    num_samples: int
    avg_grounding: float
    avg_readability: float
    tool_selection_accuracy: float
    avg_composite_reward: float
    avg_llm_judge_score: float
    hallucination_rate: float


class ModelEvaluator:
    """模型端到端评测器"""

    def __init__(self):
        self._reward = None

    @property
    def reward(self):
        if self._reward is None:
            from src.training.reward_model import CompositeReward
            self._reward = CompositeReward()
        return self._reward

    def evaluate_model(
        self,
        model_path: str,
        eval_data_path: str = None,
        use_api: bool = False,
        limit: int = None,
    ) -> EvalResult:
        """
        评测单个模型

        Args:
            model_path: 模型路径
            eval_data_path: 评测数据路径
            use_api: 是否使用 API 而非本地模型
            limit: 限制评测数量

        Returns:
            EvalResult
        """
        # 加载评测数据
        if eval_data_path is None:
            eval_data_path = str(Path(__file__).parent.parent.parent / "eval_dataset.json")

        with open(eval_data_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

        if limit:
            eval_data = eval_data[:limit]

        logger.info(f"评测 {model_path} | {len(eval_data)} 条数据")

        # 加载模型
        if use_api:
            from src.llm.client import get_llm_client
            llm = get_llm_client()
        else:
            from src.training.local_inference import LocalLLM
            llm = LocalLLM(model_path)

        # 加载 RAG pipeline 用于检索
        from src.rag.pipeline import get_rag_pipeline
        pipeline = get_rag_pipeline()

        # 逐条评测
        all_scores = []
        tool_correct = 0
        total_tool = 0

        for item in tqdm(eval_data, desc=f"评测 {Path(model_path).name}"):
            question = item["question"]
            expected_intent = item.get("expected_intent", "product_qa")

            # 检索
            retrieval = pipeline.retrieve(question)
            actual_intent = retrieval["intent"]
            context = retrieval.get("context", "")

            # 工具选择评测
            total_tool += 1
            if actual_intent == expected_intent:
                tool_correct += 1

            # 只对产品 QA 评测生成质量
            if expected_intent == "product_qa" and context:
                try:
                    if use_api:
                        answer = llm.chat_with_context(
                            question=question,
                            context=context,
                            images=retrieval.get("images", []),
                        )
                    else:
                        answer = llm.chat_with_context(
                            question=question,
                            context=context,
                            images=retrieval.get("images", []),
                        )

                    # 计算 Reward 分数
                    score = self.reward.compute(
                        answer=answer,
                        context=context,
                        question=question,
                        predicted_tool="RAG" if actual_intent == "product_qa" else "GENERAL",
                    )
                    all_scores.append(score)

                except Exception as e:
                    logger.warning(f"评测失败 (ID={item.get('id')}): {e}")

        # 汇总
        if all_scores:
            avg_grounding = sum(s.grounding for s in all_scores) / len(all_scores)
            avg_readability = sum(s.readability for s in all_scores) / len(all_scores)
            avg_composite = sum(s.composite for s in all_scores) / len(all_scores)
            # 幻觉率 = 1 - grounding
            hallucination_rate = 1.0 - avg_grounding
        else:
            avg_grounding = avg_readability = avg_composite = 0.0
            hallucination_rate = 1.0

        result = EvalResult(
            model_name=Path(model_path).name,
            num_samples=len(eval_data),
            avg_grounding=round(avg_grounding, 4),
            avg_readability=round(avg_readability, 4),
            tool_selection_accuracy=round(tool_correct / total_tool, 4) if total_tool > 0 else 0,
            avg_composite_reward=round(avg_composite, 4),
            avg_llm_judge_score=0.0,  # 需要额外调用
            hallucination_rate=round(hallucination_rate, 4),
        )

        # 打印结果
        self._print_result(result)
        return result

    def evaluate_rewards_only(
        self,
        answers_path: str,
        eval_data_path: str = None,
    ) -> List[Dict]:
        """
        仅评测已有回答的 reward 分数（不需要模型推理）
        """
        from src.training.reward_model import CompositeReward

        reward = CompositeReward()

        # 加载评测数据
        if eval_data_path:
            with open(eval_data_path, "r", encoding="utf-8") as f:
                eval_data = json.load(f)

        logger.info(f"评测 reward: {answers_path}")
        # 实际逻辑取决于 answers 格式
        # 这里提供框架，具体实现根据数据格式调整

        return []

    def compare_models(
        self,
        model_paths: List[str],
        eval_data_path: str = None,
        limit: int = None,
    ):
        """对比多个模型"""
        results = []
        for path in model_paths:
            try:
                result = self.evaluate_model(
                    model_path=path,
                    eval_data_path=eval_data_path,
                    limit=limit,
                )
                results.append(result)
            except Exception as e:
                logger.error(f"模型 {path} 评测失败: {e}")

        if results:
            self._print_comparison(results)

        return results

    def _print_result(self, result: EvalResult):
        """打印单个模型评测结果"""
        logger.info("\n" + "=" * 60)
        logger.info(f"📊 评测结果: {result.model_name}")
        logger.info(f"  样本数: {result.num_samples}")
        logger.info(f"  Grounding Score: {result.avg_grounding:.4f}")
        logger.info(f"  Hallucination Rate: {result.hallucination_rate:.4f}")
        logger.info(f"  Tool Selection Acc: {result.tool_selection_accuracy:.4f}")
        logger.info(f"  Readability Score: {result.avg_readability:.4f}")
        logger.info(f"  Composite Reward: {result.avg_composite_reward:.4f}")
        logger.info("=" * 60)

    def _print_comparison(self, results: List[EvalResult]):
        """打印模型对比表"""
        logger.info("\n" + "=" * 80)
        logger.info("📊 模型对比结果")
        logger.info("-" * 80)
        header = f"{'Model':<20} {'Grounding':>10} {'Halluc.':>10} {'ToolAcc':>10} {'Read.':>10} {'Reward':>10}"
        logger.info(header)
        logger.info("-" * 80)
        for r in results:
            line = (
                f"{r.model_name:<20} "
                f"{r.avg_grounding:>10.4f} "
                f"{r.hallucination_rate:>10.4f} "
                f"{r.tool_selection_accuracy:>10.4f} "
                f"{r.avg_readability:>10.4f} "
                f"{r.avg_composite_reward:>10.4f}"
            )
            logger.info(line)
        logger.info("=" * 80)

        # 保存对比结果
        output_path = Path(__file__).parent.parent.parent / "output" / "eval_comparison.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
        logger.info(f"对比结果已保存: {output_path}")


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(description="模型端到端评测")
    parser.add_argument("--model-path", type=str, default=None, help="模型路径")
    parser.add_argument("--eval-data", type=str, default=None, help="评测数据路径")
    parser.add_argument("--limit", type=int, default=None, help="限制评测数量")
    parser.add_argument("--use-api", action="store_true", help="使用 API 而非本地模型")
    parser.add_argument("--compare", action="store_true", help="对比模式")
    parser.add_argument("--eval-rewards", action="store_true", help="仅评测 reward")
    parser.add_argument("--answers", type=str, default=None, help="回答文件路径")
    args = parser.parse_args()

    evaluator = ModelEvaluator()

    if args.compare:
        from src.training.train_config import (
            SFT_OUTPUT_DIR, DPO_OUTPUT_DIR, GRPO_OUTPUT_DIR,
            GSPO_OUTPUT_DIR, BASE_MODEL_NAME,
        )
        models = [
            BASE_MODEL_NAME,
            str(SFT_OUTPUT_DIR),
            str(DPO_OUTPUT_DIR),
            str(GRPO_OUTPUT_DIR),
            str(GSPO_OUTPUT_DIR),
        ]
        # 过滤存在的模型
        existing = [m for m in models if Path(m).exists() or "/" in m]
        evaluator.compare_models(existing, args.eval_data, args.limit)
    elif args.eval_rewards:
        evaluator.evaluate_rewards_only(args.answers, args.eval_data)
    elif args.model_path:
        evaluator.evaluate_model(
            args.model_path, args.eval_data,
            use_api=args.use_api, limit=args.limit,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
