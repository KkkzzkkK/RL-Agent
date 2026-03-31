"""
SFT 微调训练脚本

使用 LoRA (PEFT) 对 Qwen3.5-8B 进行 SFT 微调
支持 QLoRA 4-bit 量化（显存不够时启用）

使用方法：
    # 标准训练
    python -m src.training.sft_train

    # 指定数据和输出
    python -m src.training.sft_train --data data/training/sft/sft_train.json --output models/finetuned/sft

    # 调试模式（少量步数）
    python -m src.training.sft_train --max-steps 5 --logging-steps 1

    # 启用 QLoRA 4-bit 量化
    python -m src.training.sft_train --use-4bit
"""
import sys
import argparse
from pathlib import Path
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def setup_model_and_tokenizer(model_name: str, use_4bit: bool = False):
    """
    加载基座模型和 tokenizer

    Args:
        model_name: HuggingFace 模型名
        use_4bit: 是否启用 4-bit QLoRA 量化

    Returns:
        (model, tokenizer)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"加载模型: {model_name} (4-bit={use_4bit})")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="right",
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
        import torch
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model_kwargs["quantization_config"] = bnb_config
    else:
        import torch
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    logger.info(f"模型加载完成，参数量: {model.num_parameters():,}")
    return model, tokenizer


def setup_lora(model, config):
    """
    配置 LoRA 适配器

    Args:
        model: 基座模型
        config: SFTConfig

    Returns:
        附加 LoRA 后的模型
    """
    from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training

    # 如果是 4-bit 量化模型，需要先准备
    if config.use_4bit:
        model = prepare_model_for_kbit_training(model)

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
    logger.info(
        f"LoRA 配置完成: r={config.lora_r}, alpha={config.lora_alpha}\n"
        f"  可训练参数: {trainable:,} / {total:,} "
        f"({100 * trainable / total:.2f}%)"
    )

    return model


def load_dataset(train_path: str, val_path: str = None):
    """加载训练数据"""
    from datasets import load_dataset

    data_files = {"train": train_path}
    if val_path and Path(val_path).exists():
        data_files["validation"] = val_path

    dataset = load_dataset("json", data_files=data_files)
    logger.info(f"数据集加载完成: {dataset}")
    return dataset


def train(args):
    """主训练流程"""
    from src.training.train_config import SFTConfig, BASE_MODEL_NAME, SFT_OUTPUT_DIR, ensure_training_dirs

    ensure_training_dirs()

    config = SFTConfig()

    # 覆盖命令行参数
    if args.use_4bit:
        config.use_4bit = True
    if args.epochs:
        config.num_epochs = args.epochs
    if args.lr:
        config.learning_rate = args.lr
    if args.batch_size:
        config.per_device_train_batch_size = args.batch_size

    model_name = args.model or BASE_MODEL_NAME
    output_dir = Path(args.output) if args.output else SFT_OUTPUT_DIR

    # 1. 加载模型
    model, tokenizer = setup_model_and_tokenizer(model_name, config.use_4bit)

    # 2. 配置 LoRA
    model = setup_lora(model, config)

    # 3. 加载数据
    train_path = args.data or "data/training/sft/sft_train.json"
    val_path = train_path.replace("_train.json", "_val.json")
    dataset = load_dataset(train_path, val_path)

    # 4. 训练参数
    from transformers import TrainingArguments
    from trl import SFTTrainer

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        fp16=config.fp16,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        logging_steps=args.logging_steps or config.logging_steps,
        save_steps=config.save_steps,
        eval_strategy="steps" if "validation" in dataset else "no",
        eval_steps=config.eval_steps if "validation" in dataset else None,
        save_total_limit=3,
        load_best_model_at_end="validation" in dataset,
        report_to="none",  # 不使用 wandb 等
        max_steps=args.max_steps or -1,
        seed=config.seed,
    )

    # 5. 初始化 Trainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset.get("validation"),
        processing_class=tokenizer,
        max_seq_length=config.max_seq_length,
    )

    # 6. 开始训练
    logger.info("=" * 50)
    logger.info("开始 SFT 训练...")
    logger.info(f"  模型: {model_name}")
    logger.info(f"  数据: {train_path}")
    logger.info(f"  输出: {output_dir}")
    logger.info(f"  Epochs: {config.num_epochs}")
    logger.info(f"  LR: {config.learning_rate}")
    logger.info(f"  Batch: {config.per_device_train_batch_size} × {config.gradient_accumulation_steps}")
    logger.info("=" * 50)

    train_result = trainer.train()

    # 7. 保存模型
    logger.info(f"保存模型到 {output_dir}...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # 8. 输出训练结果
    metrics = train_result.metrics
    logger.info(f"训练完成！")
    logger.info(f"  Loss: {metrics.get('train_loss', 'N/A'):.4f}")
    logger.info(f"  Runtime: {metrics.get('train_runtime', 0):.1f}s")
    logger.info(f"  Samples/s: {metrics.get('train_samples_per_second', 0):.1f}")

    # 保存训练指标
    import json
    metrics_path = output_dir / "training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"训练指标已保存: {metrics_path}")

    return trainer


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(description="SFT LoRA 微调训练")
    parser.add_argument("--model", type=str, default=None, help="基座模型名称")
    parser.add_argument("--data", type=str, default=None, help="训练数据路径")
    parser.add_argument("--output", type=str, default=None, help="模型输出目录")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--batch-size", type=int, default=None, help="批大小")
    parser.add_argument("--max-steps", type=int, default=None, help="最大步数（调试用）")
    parser.add_argument("--logging-steps", type=int, default=None, help="日志间隔")
    parser.add_argument("--use-4bit", action="store_true", help="启用 QLoRA 4-bit 量化")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
