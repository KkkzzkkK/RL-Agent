"""
训练数据格式化器

将生成的原始数据转换为 HuggingFace datasets 可用的格式
支持：Alpaca 格式（SFT）、DPO triplet 格式

使用方法：
    python -m src.training.data_formatter --mode sft
    python -m src.training.data_formatter --mode dpo
"""
import json
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Optional
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.training.train_config import (
    SFT_DATA_DIR, DPO_DATA_DIR,
    CUSTOMER_SERVICE_SYSTEM_PROMPT,
    ensure_training_dirs,
)


class DataFormatter:
    """数据格式化器"""

    def __init__(self, system_prompt: str = CUSTOMER_SERVICE_SYSTEM_PROMPT):
        self.system_prompt = system_prompt

    # ============ SFT 格式化 ============

    def format_sft_data(
        self,
        input_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
        val_ratio: float = 0.1,
    ) -> Dict[str, List]:
        """
        将 SFT 原始数据转换为 ChatML 对话格式

        输出格式（messages format，TRL SFTTrainer 推荐）：
        {
            "messages": [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."}
            ]
        }
        """
        ensure_training_dirs()

        if input_path is None:
            input_path = SFT_DATA_DIR / "sft_data.json"

        with open(input_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        logger.info(f"加载 {len(raw_data)} 条原始 SFT 数据")

        # 格式化
        formatted = []
        for sample in raw_data:
            messages = self._format_sft_messages(sample)
            if messages:
                formatted.append({"messages": messages})

        # 去重（基于 user message）
        seen = set()
        deduped = []
        for item in formatted:
            user_msg = item["messages"][-2]["content"] if len(item["messages"]) >= 2 else ""
            key = user_msg[:100]
            if key not in seen:
                seen.add(key)
                deduped.append(item)

        logger.info(f"格式化后 {len(deduped)} 条（去重去掉 {len(formatted) - len(deduped)} 条）")

        # Train/Val split
        split_idx = int(len(deduped) * (1 - val_ratio))
        train_data = deduped[:split_idx]
        val_data = deduped[split_idx:]

        logger.info(f"Train: {len(train_data)} | Val: {len(val_data)}")

        # 保存
        if output_path is None:
            output_path = SFT_DATA_DIR

        self._save_json(train_data, output_path / "sft_train.json")
        self._save_json(val_data, output_path / "sft_val.json")

        return {"train": train_data, "val": val_data}

    def _format_sft_messages(self, sample: Dict) -> Optional[List[Dict]]:
        """将单条 SFT 样本转为 messages 格式"""
        question = sample.get("instruction", "").strip()
        context = sample.get("input", "").strip()
        answer = sample.get("output", "").strip()

        if not question or not answer:
            return None

        messages = [
            {"role": "system", "content": self.system_prompt},
        ]

        # 产品QA：user message 包含 context
        if context:
            user_content = f"参考资料：\n{context}\n\n用户问题：{question}"
        else:
            user_content = question

        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": answer})

        return messages

    # ============ DPO 格式化 ============

    def format_dpo_data(
        self,
        input_path: Optional[Path] = None,
        output_path: Optional[Path] = None,
        val_ratio: float = 0.1,
    ) -> Dict[str, List]:
        """
        将 DPO 原始数据转换为 TRL DPOTrainer 格式

        输出格式：
        {
            "prompt": "system + user message",
            "chosen": "good answer",
            "rejected": "bad answer"
        }
        """
        ensure_training_dirs()

        if input_path is None:
            input_path = DPO_DATA_DIR / "dpo_data.json"

        with open(input_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        logger.info(f"加载 {len(raw_data)} 条原始 DPO 数据")

        # 格式化为 TRL DPO 格式（使用 messages 格式）
        formatted = []
        for sample in raw_data:
            item = self._format_dpo_item(sample)
            if item:
                formatted.append(item)

        logger.info(f"格式化后 {len(formatted)} 条 DPO 数据")

        # Train/Val split
        split_idx = int(len(formatted) * (1 - val_ratio))
        train_data = formatted[:split_idx]
        val_data = formatted[split_idx:]

        logger.info(f"Train: {len(train_data)} | Val: {len(val_data)}")

        # 保存
        if output_path is None:
            output_path = DPO_DATA_DIR

        self._save_json(train_data, output_path / "dpo_train.json")
        self._save_json(val_data, output_path / "dpo_val.json")

        return {"train": train_data, "val": val_data}

    def _format_dpo_item(self, sample: Dict) -> Optional[Dict]:
        """将单条 DPO 样本转为 TRL 格式"""
        prompt = sample.get("prompt", "").strip()
        chosen = sample.get("chosen", "").strip()
        rejected = sample.get("rejected", "").strip()

        if not prompt or not chosen or not rejected:
            return None

        # 使用 messages 格式（TRL 推荐）
        return {
            "prompt": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            "chosen": [
                {"role": "assistant", "content": chosen},
            ],
            "rejected": [
                {"role": "assistant", "content": rejected},
            ],
        }

    # ============ 工具方法 ============

    def _save_json(self, data: list, path: Path):
        """保存 JSON"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"已保存: {path} ({len(data)} 条)")


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(description="训练数据格式化")
    parser.add_argument(
        "--mode", type=str, required=True,
        choices=["sft", "dpo", "all"],
    )
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    args = parser.parse_args()

    formatter = DataFormatter()

    if args.mode in ("sft", "all"):
        input_p = Path(args.input) if args.input else None
        output_p = Path(args.output) if args.output else None
        formatter.format_sft_data(input_p, output_p, args.val_ratio)

    if args.mode in ("dpo", "all"):
        input_p = Path(args.input) if args.input and args.mode == "dpo" else None
        output_p = Path(args.output) if args.output and args.mode == "dpo" else None
        formatter.format_dpo_data(input_p, output_p, args.val_ratio)


if __name__ == "__main__":
    main()
