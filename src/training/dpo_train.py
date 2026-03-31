"""
DPO 偏好训练脚本

使用 TRL DPOTrainer 对 SFT 后的模型进行偏好优化
使模型更倾向生成 grounded、结构化的回答

使用方法：
    # 标准训练（基于 SFT 模型继续训练）
    python -m src.training.dpo_train

    # 指定 SFT 模型和数据
    python -m src.training.dpo_train --sft-model models/finetuned/sft --data data/training/dpo/dpo_train.json

    # 调试模式
    python -m src.training.dpo_train --max-steps 5

    # QLoRA 4-bit
    python -m src.training.dpo_train --use-4bit
"""
import sys
import argparse
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def load_dpo_model(model_path: str, use_4bit: bool = False):
    """
    加载 SFT 后的模型用于 DPO 训练

    Args:
        model_path: SFT 模型路径（LoRA adapter）
        use_4bit: 是否使用 4-bit 量化

    Returns:
        (model, tokenizer, ref_model_or_None)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, AutoPeftModelForCausalLM
    import torch

    logger.info(f"加载 SFT 模型: {model_path}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="left",  # DPO 需要 left padding
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model
    model_kwargs = {
        "trust_remote_code": True,
        "device_map": "auto",
    }

    if use_4bit:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = bnb_config
    else:
        model_kwargs["torch_dtype"] = torch.float16

    # 加载 PEFT 模型
    try:
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_path, **model_kwargs
        )
        logger.info("加载 PEFT LoRA 模型成功")
    except Exception:
        # 如果不是 PEFT 模型，直接加载
        model = AutoModelForCausalLM.from_pretrained(
            model_path, **model_kwargs
        )
        logger.info("加载完整模型成功")

    logger.info(f"模型参数量: {model.num_parameters():,}")
    return model, tokenizer


def load_dataset(train_path: str, val_path: str = None):
    """加载 DPO 训练数据"""
    from datasets import load_dataset

    data_files = {"train": train_path}
    if val_path and Path(val_path).exists():
        data_files["validation"] = val_path

    dataset = load_dataset("json", data_files=data_files)
    logger.info(f"DPO 数据集: {dataset}")
    return dataset


def train(args):
    """DPO 主训练流程"""
    from src.training.train_config import (
        DPOConfig, SFT_OUTPUT_DIR, DPO_OUTPUT_DIR, BASE_MODEL_NAME,
        ensure_training_dirs,
    )

    ensure_training_dirs()

    config = DPOConfig()

    # 覆盖命令行参数
    if args.use_4bit:
        config.use_4bit = True
    if args.epochs:
        config.num_epochs = args.epochs
    if args.lr:
        config.learning_rate = args.lr
    if args.beta:
        config.beta = args.beta

    sft_model_path = args.sft_model or str(SFT_OUTPUT_DIR)
    output_dir = Path(args.output) if args.output else DPO_OUTPUT_DIR

    # 1. 加载模型
    model, tokenizer = load_dpo_model(sft_model_path, config.use_4bit)

    # 2. 配置新的 LoRA（DPO 用独立的 LoRA）
    from peft import LoraConfig, get_peft_model, TaskType

    # 检查模型是否已经有 LoRA adapter
    if hasattr(model, 'peft_config'):
        # 合并已有的 LoRA 再加新的
        logger.info("合并 SFT LoRA 权重...")
        model = model.merge_and_unload()

    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=config.lora_target_modules,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    trainable, total = model.get_nb_trainable_parameters()
    logger.info(f"DPO LoRA: 可训练 {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # 3. 加载数据
    train_path = args.data or "data/training/dpo/dpo_train.json"
    val_path = train_path.replace("_train.json", "_val.json")
    dataset = load_dataset(train_path, val_path)

    # 4. DPO 训练参数
    from transformers import TrainingArguments
    from trl import DPOTrainer, DPOConfig as TRLDPOConfig

    dpo_config = TRLDPOConfig(
        output_dir=str(output_dir),
        beta=config.beta,
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        fp16=config.fp16,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        logging_steps=args.logging_steps or config.logging_steps,
        save_steps=config.save_steps,
        eval_strategy="steps" if "validation" in dataset else "no",
        eval_steps=config.eval_steps if "validation" in dataset else None,
        save_total_limit=2,
        report_to="none",
        max_steps=args.max_steps or -1,
        max_length=config.max_length,
        max_prompt_length=config.max_prompt_length,
        seed=config.seed,
        remove_unused_columns=False,
    )

    # 5. 初始化 DPO Trainer
    trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        processing_class=tokenizer,
    )

    # 6. 开始训练
    logger.info("=" * 50)
    logger.info("开始 DPO 训练...")
    logger.info(f"  SFT 模型: {sft_model_path}")
    logger.info(f"  Beta (KL惩罚): {config.beta}")
    logger.info(f"  数据: {train_path}")
    logger.info(f"  输出: {output_dir}")
    logger.info(f"  Epochs: {config.num_epochs}")
    logger.info(f"  LR: {config.learning_rate}")
    logger.info("=" * 50)

    train_result = trainer.train()

    # 7. 保存模型
    logger.info(f"保存 DPO 模型到 {output_dir}...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # 8. 输出训练结果
    metrics = train_result.metrics
    logger.info("DPO 训练完成！")
    logger.info(f"  Loss: {metrics.get('train_loss', 'N/A')}")
    logger.info(f"  Runtime: {metrics.get('train_runtime', 0):.1f}s")

    # 保存指标
    import json
    metrics_path = output_dir / "dpo_training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    return trainer


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(description="DPO 偏好训练")
    parser.add_argument("--sft-model", type=str, default=None, help="SFT 模型路径")
    parser.add_argument("--data", type=str, default=None, help="DPO 训练数据路径")
    parser.add_argument("--output", type=str, default=None, help="模型输出目录")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--beta", type=float, default=None, help="DPO beta 参数")
    parser.add_argument("--max-steps", type=int, default=None, help="最大步数（调试用）")
    parser.add_argument("--logging-steps", type=int, default=None, help="日志间隔")
    parser.add_argument("--use-4bit", action="store_true", help="启用 QLoRA 4-bit 量化")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
