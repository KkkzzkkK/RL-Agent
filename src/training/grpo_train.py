"""
GRPO (Group Relative Policy Optimization) 训练脚本

DeepSeek-R1 提出的 RL 算法，无需独立 reward model，
通过同组内多个采样的相对优势来估计策略梯度。

核心思路：
  1. 对每个 prompt 采样 group_size 个回答
  2. 用 reward function 对每个回答打分
  3. 组内归一化 reward → 相对优势
  4. 用优势加权的策略梯度更新模型

使用方法：
    # 标准训练（基于 SFT 模型）
    python -m src.training.grpo_train

    # 指定 SFT 模型和数据
    python -m src.training.grpo_train --sft-model models/finetuned/sft --data data/training/sft/sft_data.json

    # QLoRA 4-bit
    python -m src.training.grpo_train --use-4bit

    # 调试模式
    python -m src.training.grpo_train --max-steps 5

    # 调整超参数
    python -m src.training.grpo_train --group-size 8 --kl-coef 0.1
"""
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ==================== Reward Function ====================

def build_reward_fn():
    """
    构建 GRPO 使用的 reward 函数

    使用 CompositeReward 多维评分：
      - grounding: 回答是否基于证据
      - tool_selection: 工具选择正确性
      - readability: 结构化/可读性
      - rule_accuracy: 售后规则准确性
      - image_relevance: 图片引用相关性

    Returns:
        callable: reward_fn(completions, prompts) -> List[float]
    """
    from src.training.reward_model import CompositeReward

    reward_calculator = CompositeReward()

    def reward_fn(completions: list, **kwargs) -> list:
        """
        GRPO reward 函数

        Args:
            completions: 模型生成的回答列表（每个元素是一个 completion dict 或 str）
            **kwargs: 额外参数（prompts 等由 GRPOTrainer 传入）

        Returns:
            List[float]: 每个 completion 的 reward 分数
        """
        prompts = kwargs.get("prompts", [])
        rewards = []

        for i, completion in enumerate(completions):
            # 提取文本
            if isinstance(completion, dict):
                answer = completion.get("content", completion.get("text", str(completion)))
            elif isinstance(completion, list):
                # 多 turn 格式：取最后一条
                answer = completion[-1].get("content", "") if completion else ""
            else:
                answer = str(completion)

            # 提取对应 prompt 中的 context
            prompt_text = ""
            if i < len(prompts):
                p = prompts[i]
                if isinstance(p, list):
                    prompt_text = " ".join(
                        m.get("content", "") for m in p if isinstance(m, dict)
                    )
                elif isinstance(p, str):
                    prompt_text = p
                else:
                    prompt_text = str(p)

            # 从 prompt 中分离 context 和 question
            context, question = _parse_prompt(prompt_text)

            # 计算多维 reward
            try:
                score = reward_calculator.compute(
                    answer=answer,
                    context=context,
                    question=question,
                    predicted_tool="product_qa",
                )
                rewards.append(score.composite)
            except Exception as e:
                logger.warning(f"Reward 计算失败: {e}")
                rewards.append(0.0)

        return rewards

    return reward_fn


def _parse_prompt(prompt_text: str):
    """
    从 prompt 文本中分离 context 和 question

    支持格式：
      参考资料：\n{context}\n\n用户问题：{question}
    """
    if "用户问题：" in prompt_text:
        parts = prompt_text.split("用户问题：", 1)
        context = parts[0].replace("参考资料：", "").strip()
        question = parts[1].strip()
    elif "用户问题:" in prompt_text:
        parts = prompt_text.split("用户问题:", 1)
        context = parts[0].replace("参考资料:", "").strip()
        question = parts[1].strip()
    else:
        context = prompt_text
        question = prompt_text[-200:]  # 取尾部作为 question 近似

    return context, question


# ==================== 数据准备 ====================

def prepare_grpo_dataset(data_path: str, tokenizer=None):
    """
    准备 GRPO 训练数据

    GRPO 需要 prompt-only 数据集，每条数据只有 prompt，
    模型在训练时动态生成 completions。

    数据格式要求：每条数据包含 "prompt" 字段（chat messages 格式）

    Args:
        data_path: SFT 数据路径（复用 SFT 数据，只取 prompt 部分）
        tokenizer: tokenizer（用于 chat template）

    Returns:
        Dataset
    """
    from datasets import Dataset

    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    prompts = []
    for item in raw_data:
        # 兼容 SFT 数据格式 和 DPO 数据格式
        if "instruction" in item:
            # SFT 格式
            context = item.get("input", "")
            question = item["instruction"]

            # 构造 chat messages
            system_msg = {
                "role": "system",
                "content": (
                    "你是一个专业的产品客服智能体，负责根据产品使用手册为用户解答问题。"
                    "回答必须严格基于参考资料，使用结构化格式，不得编造。"
                ),
            }
            user_content = f"参考资料：\n{context}\n\n用户问题：{question}" if context else question
            user_msg = {"role": "user", "content": user_content}

            prompts.append({"prompt": [system_msg, user_msg]})

        elif "prompt" in item:
            # DPO 格式：直接有 prompt 文本
            prompt_text = item["prompt"]
            system_msg = {
                "role": "system",
                "content": (
                    "你是一个专业的产品客服智能体，负责根据产品使用手册为用户解答问题。"
                    "回答必须严格基于参考资料，使用结构化格式，不得编造。"
                ),
            }
            user_msg = {"role": "user", "content": prompt_text}
            prompts.append({"prompt": [system_msg, user_msg]})

    logger.info(f"GRPO 数据准备完成: {len(prompts)} 条 prompt")
    return Dataset.from_list(prompts)


# ==================== 模型加载 ====================

def load_grpo_model(model_path: str, use_4bit: bool = False):
    """
    加载 SFT 后的模型用于 GRPO 训练

    Args:
        model_path: SFT 模型路径（LoRA adapter 或完整模型）
        use_4bit: 是否使用 4-bit 量化

    Returns:
        (model, tokenizer)
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    logger.info(f"加载模型: {model_path} (4-bit={use_4bit})")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="left",  # 生成式任务用 left padding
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

    # 尝试加载 PEFT 模型
    try:
        from peft import AutoPeftModelForCausalLM
        model = AutoPeftModelForCausalLM.from_pretrained(
            model_path, **model_kwargs
        )
        logger.info("加载 PEFT LoRA 模型成功，合并权重...")
        model = model.merge_and_unload()
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, **model_kwargs
        )
        logger.info("加载完整模型成功")

    logger.info(f"模型参数量: {model.num_parameters():,}")
    return model, tokenizer


# ==================== 主训练流程 ====================

def train(args):
    """GRPO 主训练流程"""
    from src.training.train_config import (
        GRPOConfig, SFT_OUTPUT_DIR, GRPO_OUTPUT_DIR, BASE_MODEL_NAME,
        ensure_training_dirs,
    )

    ensure_training_dirs()

    config = GRPOConfig()

    # 覆盖命令行参数
    if args.use_4bit:
        config.use_4bit = True
    if args.epochs:
        config.num_epochs = args.epochs
    if args.lr:
        config.learning_rate = args.lr
    if args.group_size:
        config.group_size = args.group_size
    if args.kl_coef:
        config.kl_coef = args.kl_coef

    sft_model_path = args.sft_model or str(SFT_OUTPUT_DIR)
    output_dir = Path(args.output) if args.output else GRPO_OUTPUT_DIR

    # 1. 加载模型
    model, tokenizer = load_grpo_model(sft_model_path, config.use_4bit)

    # 2. 配置 LoRA
    from peft import LoraConfig, get_peft_model, TaskType

    if config.use_4bit:
        from peft import prepare_model_for_kbit_training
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
        f"GRPO LoRA: 可训练 {trainable:,} / {total:,} ({100*trainable/total:.2f}%)"
    )

    # 3. 加载数据
    data_path = args.data or "data/training/sft/sft_data.json"
    dataset = prepare_grpo_dataset(data_path, tokenizer)

    # 4. 构建 reward function
    reward_fn = build_reward_fn()

    # 5. GRPO 训练配置
    from trl import GRPOConfig as TRLGRPOConfig, GRPOTrainer

    grpo_config = TRLGRPOConfig(
        output_dir=str(output_dir),
        num_train_epochs=config.num_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        fp16=config.fp16,
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        logging_steps=args.logging_steps or config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=2,
        report_to="none",
        max_steps=args.max_steps or -1,
        seed=config.seed,
        # GRPO 特有参数
        num_generations=config.group_size,
        max_completion_length=config.max_new_tokens,
        # KL 惩罚（保持与 SFT 模型接近）
    )

    # 6. 初始化 GRPO Trainer
    trainer = GRPOTrainer(
        model=model,
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        reward_funcs=reward_fn,
    )

    # 7. 开始训练
    logger.info("=" * 60)
    logger.info("🚀 开始 GRPO 训练...")
    logger.info(f"  SFT 模型: {sft_model_path}")
    logger.info(f"  Group Size: {config.group_size}")
    logger.info(f"  KL Coef: {config.kl_coef}")
    logger.info(f"  数据: {data_path} ({len(dataset)} prompts)")
    logger.info(f"  输出: {output_dir}")
    logger.info(f"  Epochs: {config.num_epochs}")
    logger.info(f"  LR: {config.learning_rate}")
    logger.info(f"  Batch: {config.per_device_train_batch_size} × {config.gradient_accumulation_steps}")
    logger.info("=" * 60)

    train_result = trainer.train()

    # 8. 保存模型
    logger.info(f"保存 GRPO 模型到 {output_dir}...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # 9. 输出训练结果
    metrics = train_result.metrics
    logger.info("GRPO 训练完成！")
    logger.info(f"  Loss: {metrics.get('train_loss', 'N/A')}")
    logger.info(f"  Runtime: {metrics.get('train_runtime', 0):.1f}s")

    # 保存指标
    metrics_path = output_dir / "grpo_training_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"训练指标已保存: {metrics_path}")

    return trainer


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(description="GRPO 训练 (Group Relative Policy Optimization)")
    parser.add_argument("--sft-model", type=str, default=None, help="SFT 模型路径")
    parser.add_argument("--data", type=str, default=None, help="训练数据路径（SFT 格式）")
    parser.add_argument("--output", type=str, default=None, help="模型输出目录")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--group-size", type=int, default=None, help="GRPO 每 prompt 采样数")
    parser.add_argument("--kl-coef", type=float, default=None, help="KL 惩罚系数")
    parser.add_argument("--max-steps", type=int, default=None, help="最大步数（调试用）")
    parser.add_argument("--logging-steps", type=int, default=None, help="日志间隔")
    parser.add_argument("--use-4bit", action="store_true", help="启用 QLoRA 4-bit 量化")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
