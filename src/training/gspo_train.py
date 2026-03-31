"""
GSPO (Group Sequence Policy Optimization) 训练脚本
使用方法：
    # 标准训练（基于 SFT 模型）
    python -m src.training.gspo_train

    # 指定参数
    python -m src.training.gspo_train --sft-model models/finetuned/sft --group-size 8

    # QLoRA 4-bit
    python -m src.training.gspo_train --use-4bit

    # 调试模式
    python -m src.training.gspo_train --max-steps 5

    # 调整裁剪系数
    python -m src.training.gspo_train --clip-epsilon 0.2
"""
import sys
import json
import copy
import math
import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ==================== 序列级 Log Probability 计算 ====================

def compute_sequence_logprobs(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_lengths: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算序列中每个 completion token 的 log probability

    Args:
        model: 语言模型
        input_ids: [B, T] 完整序列 (prompt + completion)
        attention_mask: [B, T] 注意力掩码
        prompt_lengths: [B] 每个序列中 prompt 的长度

    Returns:
        token_logprobs: [B, T] 每个 token 的 log prob（prompt 部分为 0）
        completion_mask: [B, T] completion 部分的掩码
    """
    with torch.amp.autocast("cuda", dtype=torch.float16):
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    # logits: [B, T, V] → 取 [B, T-1, V]（预测下一个 token）
    logits = outputs.logits[:, :-1, :]
    target_ids = input_ids[:, 1:]  # [B, T-1]

    # 计算每个 token 的 log prob
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_logprobs = log_probs.gather(
        dim=-1,
        index=target_ids.unsqueeze(-1),
    ).squeeze(-1)  # [B, T-1]

    # 构造 completion mask：只关注 completion 部分的 token
    B, T_minus_1 = token_logprobs.shape
    completion_mask = torch.zeros_like(token_logprobs)
    for i in range(B):
        # prompt_lengths[i] 是 prompt token 数
        # target 序列从 index 0 开始对应 input_ids 的 index 1
        # completion 从 prompt_lengths[i] - 1 开始（在 target 中）
        start = max(0, prompt_lengths[i].item() - 1)
        end = attention_mask[i, 1:].sum().item()  # 有效 token 数
        completion_mask[i, start:end] = 1.0

    return token_logprobs, completion_mask


# ==================== GSPO 核心算法 ====================

class GSPOTrainer:
    """
    GSPO (Group Sequence Policy Optimization) 训练器

    实现 Qwen3 论文中的序列级 RL 优化：
    1. 对每个 prompt 采样 G 个回答
    2. 用 CompositeReward 打分 → 组内归一化 → 相对优势 Â_i
    3. 计算序列级重要性比率 s_i(θ) (长度归一化)
    4. PPO-style clipped objective 更新策略

    面试讲法：
    "GSPO 是 Qwen3 核心的 RL 算法。关键创新是将重要性比率从 token 级别
     提升到序列级别——对每个序列计算长度归一化的 log-ratio，然后用 PPO 的
     clip 机制在序列层面做优化。这带来三个好处：(1) 更高效，因为序列级操作
     天然降低了方差；(2) 更稳定，根本解决了 MoE 模型的 RL 训练崩溃问题；
     (3) 对精度更宽容，有望简化 RL 基础设施。"
    """

    def __init__(
        self,
        model,
        ref_model,
        tokenizer,
        reward_calculator,
        optimizer,
        scheduler,
        config,
    ):
        self.model = model
        self.ref_model = ref_model  # π_θ_old（冻结）
        self.tokenizer = tokenizer
        self.reward_calculator = reward_calculator
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config

        # 冻结 ref_model
        for param in self.ref_model.parameters():
            param.requires_grad = False

        self.global_step = 0
        self.device = next(model.parameters()).device

        logger.info(
            f"GSPOTrainer 初始化: group_size={config.group_size}, "
            f"clip_ε={config.clip_epsilon}, "
            f"ref_update_interval={config.ref_update_interval}"
        )

    @torch.no_grad()
    def generate_group(
        self,
        prompt_text: str,
    ) -> List[str]:
        """
        对单个 prompt 生成 group_size 个回答

        Args:
            prompt_text: 格式化后的 prompt

        Returns:
            List[str]: G 个 completion 文本
        """
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_prompt_length,
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            do_sample=True,
            top_p=0.9,
            num_return_sequences=self.config.group_size,
            pad_token_id=self.tokenizer.pad_token_id,
        )

        input_len = inputs["input_ids"].shape[1]
        completions = []
        for output in outputs:
            completion = self.tokenizer.decode(
                output[input_len:],
                skip_special_tokens=True,
            )
            completions.append(completion.strip())

        return completions

    def compute_rewards_and_advantages(
        self,
        completions: List[str],
        context: str,
        question: str,
    ) -> Tuple[List[float], torch.Tensor]:
        """
        计算组内 reward 并归一化为相对优势

        组内归一化: Â_i = (r_i - mean(r)) / (std(r) + 1e-8)

        Args:
            completions: G 个 completion 文本
            context: 参考资料
            question: 用户问题

        Returns:
            rewards: 原始 reward 列表
            advantages: [G] 归一化后的相对优势
        """
        rewards = []
        for comp in completions:
            try:
                score = self.reward_calculator.compute(
                    answer=comp,
                    context=context,
                    question=question,
                    predicted_tool="product_qa",
                )
                rewards.append(score.composite)
            except Exception as e:
                logger.warning(f"Reward 计算失败: {e}")
                rewards.append(0.0)

        # 组内归一化 → 相对优势
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        mean_r = rewards_tensor.mean()
        std_r = rewards_tensor.std()
        advantages = (rewards_tensor - mean_r) / (std_r + 1e-8)

        return rewards, advantages.to(self.device)

    def compute_importance_ratios(
        self,
        prompt_text: str,
        completions: List[str],
    ) -> Tuple[torch.Tensor, float]:
        """
        计算序列级重要性比率 s_i(θ)

        s_i(θ) = exp(1/|y_i| * Σ_t log π_θ(y_{i,t}|x,y_{i,<t}) / π_old(y_{i,t}|x,y_{i,<t}))

        这里进行长度归一化以降低方差并统一 s_i(θ) 的数值范围。

        Args:
            prompt_text: 输入 prompt
            completions: G 个 completion 文本

        Returns:
            ratios: [G] 序列级重要性比率
            avg_ratio: 平均比率（用于监控）
        """
        # 编码 prompt + completion 为完整序列
        full_texts = [prompt_text + comp for comp in completions]
        prompt_encoding = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_prompt_length,
        )
        prompt_length = prompt_encoding["input_ids"].shape[1]

        batch = self.tokenizer(
            full_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
        ).to(self.device)

        prompt_lengths = torch.full(
            (len(completions),),
            prompt_length,
            dtype=torch.long,
            device=self.device,
        )

        # 当前策略 π_θ 的 log probs
        current_logprobs, completion_mask = compute_sequence_logprobs(
            self.model,
            batch["input_ids"],
            batch["attention_mask"],
            prompt_lengths,
        )

        # 参考策略 π_θ_old 的 log probs
        with torch.no_grad():
            old_logprobs, _ = compute_sequence_logprobs(
                self.ref_model,
                batch["input_ids"],
                batch["attention_mask"],
                prompt_lengths,
            )

        # 序列级重要性比率（长度归一化）
        # log_ratio = 1/|y_i| * Σ_t (log π_θ - log π_old)
        log_ratios = (current_logprobs - old_logprobs) * completion_mask  # [B, T-1]
        completion_lengths = completion_mask.sum(dim=1).clamp(min=1)  # [B]
        avg_log_ratios = log_ratios.sum(dim=1) / completion_lengths  # [B]

        # s_i(θ) = exp(avg_log_ratio)
        ratios = torch.exp(avg_log_ratios)  # [B]

        return ratios, ratios.mean().item()

    def compute_gspo_loss(
        self,
        ratios: torch.Tensor,
        advantages: torch.Tensor,
        epsilon: float,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        GSPO 序列级 clipped objective

        J_GSPO = 1/G * Σ_i min(s_i * Â_i, clip(s_i, 1-ε, 1+ε) * Â_i)

        取负号作为 loss（梯度下降 = 目标上升）

        Args:
            ratios: [G] 序列级重要性比率 s_i(θ)
            advantages: [G] 组内相对优势 Â_i
            epsilon: 裁剪系数

        Returns:
            loss: 标量 loss
            stats: 训练统计信息
        """
        # Unclipped objective
        surr1 = ratios * advantages

        # Clipped objective
        clipped_ratios = torch.clamp(ratios, 1 - epsilon, 1 + epsilon)
        surr2 = clipped_ratios * advantages

        # 取 min（保守更新）
        loss = -torch.min(surr1, surr2).mean()

        # 统计信息
        with torch.no_grad():
            clip_fraction = (
                (ratios < 1 - epsilon) | (ratios > 1 + epsilon)
            ).float().mean().item()

        stats = {
            "loss": loss.item(),
            "ratio_mean": ratios.mean().item(),
            "ratio_std": ratios.std().item(),
            "ratio_min": ratios.min().item(),
            "ratio_max": ratios.max().item(),
            "advantage_mean": advantages.mean().item(),
            "advantage_std": advantages.std().item(),
            "clip_fraction": clip_fraction,
        }

        return loss, stats

    def train_step(
        self,
        prompt_item: Dict,
    ) -> Optional[Dict[str, float]]:
        """
        GSPO 单步训练

        流程:
        1. 构造 prompt → 生成 G 个回答
        2. CompositeReward 打分 → 组内归一化优势
        3. 计算序列级重要性比率 s_i(θ)
        4. PPO-style clipped loss → 反向传播

        Args:
            prompt_item: 训练数据项

        Returns:
            训练统计信息或 None（生成失败时）
        """
        context = prompt_item.get("context", prompt_item.get("input", ""))
        question = prompt_item.get("question", prompt_item.get("instruction", ""))

        # 构造格式化 prompt
        if context:
            prompt_text = f"参考资料：\n{context[:1000]}\n\n用户问题：{question}"
        else:
            prompt_text = question

        messages = [
            {"role": "system", "content": "你是一个专业的产品客服智能体，负责根据产品使用手册为用户解答问题。"},
            {"role": "user", "content": prompt_text},
        ]
        try:
            formatted = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            formatted = (
                f"<|im_start|>system\n你是一个专业的产品客服智能体。<|im_end|>\n"
                f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )

        # 1. 在线采样 G 个回答
        try:
            completions = self.generate_group(formatted)
        except Exception as e:
            logger.warning(f"生成失败: {e}")
            return None

        if len(completions) < 2:
            return None

        # 2. 计算 reward → 组内归一化优势
        rewards, advantages = self.compute_rewards_and_advantages(
            completions, context, question,
        )

        # 3. 计算序列级重要性比率 s_i(θ)
        ratios, avg_ratio = self.compute_importance_ratios(formatted, completions)

        # 4. GSPO clipped loss
        loss, stats = self.compute_gspo_loss(
            ratios, advantages, self.config.clip_epsilon,
        )

        # 5. 反向传播
        loss.backward()

        # 添加额外统计
        stats["avg_reward"] = sum(rewards) / len(rewards)
        stats["max_reward"] = max(rewards)
        stats["min_reward"] = min(rewards)
        stats["num_completions"] = len(completions)

        return stats

    def update_reference_model(self):
        """同步更新 reference model π_θ_old ← π_θ"""
        self.ref_model.load_state_dict(self.model.state_dict())
        for param in self.ref_model.parameters():
            param.requires_grad = False
        logger.info(f"[Step {self.global_step}] Reference model 已更新")

    def train(
        self,
        prompts: List[Dict],
        output_dir: Path,
        max_steps: int = -1,
    ) -> Dict:
        """
        GSPO 完整训练循环

        Args:
            prompts: 训练 prompt 列表
            output_dir: 模型输出目录
            max_steps: 最大步数（-1 为不限制）

        Returns:
            训练指标字典
        """
        self.model.train()
        output_dir.mkdir(parents=True, exist_ok=True)

        total_steps = len(prompts) * self.config.num_iterations
        if max_steps > 0:
            total_steps = min(total_steps, max_steps)

        logger.info("=" * 60)
        logger.info("🚀 开始 GSPO 训练 (Group Sequence Policy Optimization)")
        logger.info(f"  Prompts: {len(prompts)}")
        logger.info(f"  Iterations: {self.config.num_iterations}")
        logger.info(f"  Total Steps: {total_steps}")
        logger.info(f"  Group Size: {self.config.group_size}")
        logger.info(f"  Clip ε: {self.config.clip_epsilon}")
        logger.info(f"  Ref Update Interval: {self.config.ref_update_interval}")
        logger.info(f"  LR: {self.config.learning_rate}")
        logger.info(f"  Grad Accum: {self.config.gradient_accumulation_steps}")
        logger.info("=" * 60)

        all_stats = []
        accum_loss = 0.0
        accum_steps = 0
        best_avg_reward = -float("inf")

        self.optimizer.zero_grad()

        pbar = tqdm(total=total_steps, desc="GSPO Training")

        for iteration in range(self.config.num_iterations):
            logger.info(f"\n📋 Iteration {iteration + 1}/{self.config.num_iterations}")

            for i, prompt_item in enumerate(prompts):
                if max_steps > 0 and self.global_step >= max_steps:
                    break

                # 训练一步
                stats = self.train_step(prompt_item)

                if stats is None:
                    continue

                accum_loss += stats["loss"]
                accum_steps += 1

                # Gradient accumulation + 更新
                if accum_steps % self.config.gradient_accumulation_steps == 0:
                    # 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.max_grad_norm,
                    )
                    self.optimizer.step()
                    if self.scheduler is not None:
                        self.scheduler.step()
                    self.optimizer.zero_grad()

                self.global_step += 1
                all_stats.append(stats)
                pbar.update(1)

                # 日志
                if self.global_step % self.config.logging_steps == 0:
                    recent = all_stats[-self.config.logging_steps:]
                    avg_loss = sum(s["loss"] for s in recent) / len(recent)
                    avg_reward = sum(s["avg_reward"] for s in recent) / len(recent)
                    avg_ratio = sum(s["ratio_mean"] for s in recent) / len(recent)
                    avg_clip = sum(s["clip_fraction"] for s in recent) / len(recent)

                    logger.info(
                        f"[Step {self.global_step}] "
                        f"loss={avg_loss:.4f} | "
                        f"reward={avg_reward:.4f} | "
                        f"ratio_μ={avg_ratio:.4f} | "
                        f"clip%={avg_clip:.2%}"
                    )

                # 更新 reference model
                if self.global_step % self.config.ref_update_interval == 0:
                    self.update_reference_model()

                # 保存检查点
                if self.global_step % self.config.save_steps == 0:
                    ckpt_dir = output_dir / f"checkpoint-{self.global_step}"
                    self.model.save_pretrained(str(ckpt_dir))
                    self.tokenizer.save_pretrained(str(ckpt_dir))
                    logger.info(f"检查点已保存: {ckpt_dir}")

            if max_steps > 0 and self.global_step >= max_steps:
                break

        pbar.close()

        # 最终残余梯度更新
        if accum_steps % self.config.gradient_accumulation_steps != 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm,
            )
            self.optimizer.step()
            self.optimizer.zero_grad()

        # 汇总指标
        metrics = {
            "total_steps": self.global_step,
            "avg_loss": sum(s["loss"] for s in all_stats) / max(1, len(all_stats)),
            "avg_reward": sum(s["avg_reward"] for s in all_stats) / max(1, len(all_stats)),
            "avg_ratio_mean": sum(s["ratio_mean"] for s in all_stats) / max(1, len(all_stats)),
            "avg_clip_fraction": sum(s["clip_fraction"] for s in all_stats) / max(1, len(all_stats)),
            "final_reward": all_stats[-1]["avg_reward"] if all_stats else 0.0,
            "group_size": self.config.group_size,
            "clip_epsilon": self.config.clip_epsilon,
            "num_iterations": self.config.num_iterations,
        }

        return metrics


# ==================== 主训练流程 ====================

def train(args):
    """GSPO 主训练流程"""
    from src.training.train_config import (
        GSPOConfig, SFT_OUTPUT_DIR, GSPO_OUTPUT_DIR, BASE_MODEL_NAME,
        ensure_training_dirs,
    )
    from src.training.reward_model import CompositeReward

    ensure_training_dirs()

    config = GSPOConfig()

    # 覆盖命令行参数
    if args.use_4bit:
        config.use_4bit = True
    if args.group_size:
        config.group_size = args.group_size
    if args.clip_epsilon is not None:
        config.clip_epsilon = args.clip_epsilon
    if args.lr:
        config.learning_rate = args.lr
    if args.iterations:
        config.num_iterations = args.iterations
    if args.ref_update_interval:
        config.ref_update_interval = args.ref_update_interval

    sft_model_path = args.sft_model or str(SFT_OUTPUT_DIR)
    output_dir = Path(args.output) if args.output else GSPO_OUTPUT_DIR

    # 1. 加载 SFT 模型
    from src.training.grpo_train import load_grpo_model
    model, tokenizer = load_grpo_model(sft_model_path, config.use_4bit)

    # 2. 配置 LoRA
    from peft import LoraConfig, get_peft_model, TaskType

    if hasattr(model, "peft_config"):
        model = model.merge_and_unload()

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
        f"GSPO LoRA: 可训练 {trainable:,} / {total:,} ({100*trainable/total:.2f}%)"
    )

    # 3. 创建 reference model（冻结副本）
    # 使用 deepcopy 创建独立的 reference model
    logger.info("创建 reference model π_θ_old ...")
    ref_model = copy.deepcopy(model)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False
    logger.info("Reference model 创建完成")

    # 4. 准备 reward 计算器
    reward_calculator = CompositeReward()

    # 5. 加载 prompt 数据
    data_path = args.data or "data/training/sft/sft_data.json"
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # 只取产品 QA 数据（有 context 的）
    prompts = [
        item for item in raw_data
        if item.get("tool_label") == "RAG" or item.get("input", "")
    ]
    if args.limit:
        prompts = prompts[:args.limit]

    logger.info(f"加载 {len(prompts)} 条 prompt 数据")

    # 6. 配置优化器和学习率调度
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    total_steps = len(prompts) * config.num_iterations
    if args.max_steps and args.max_steps > 0:
        total_steps = min(total_steps, args.max_steps)

    warmup_steps = int(total_steps * config.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        total_steps=max(1, total_steps // config.gradient_accumulation_steps),
        pct_start=config.warmup_ratio,
        anneal_strategy="cos",
    )

    # 7. 初始化 GSPOTrainer
    trainer = GSPOTrainer(
        model=model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        reward_calculator=reward_calculator,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
    )

    # 8. 开始训练
    metrics = trainer.train(
        prompts=prompts,
        output_dir=output_dir,
        max_steps=args.max_steps or -1,
    )

    # 9. 保存最终模型
    logger.info(f"保存 GSPO 模型到 {output_dir}...")
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # 10. 输出训练结果
    logger.info("GSPO 训练完成！")
    logger.info(f"  Total Steps: {metrics['total_steps']}")
    logger.info(f"  Avg Loss: {metrics['avg_loss']:.4f}")
    logger.info(f"  Avg Reward: {metrics['avg_reward']:.4f}")
    logger.info(f"  Avg Ratio Mean: {metrics['avg_ratio_mean']:.4f}")
    logger.info(f"  Avg Clip Fraction: {metrics['avg_clip_fraction']:.2%}")
    logger.info(f"  Final Reward: {metrics['final_reward']:.4f}")

    # 保存指标
    metrics_path = output_dir / "gspo_training_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info(f"训练指标已保存: {metrics_path}")

    return trainer


# ==================== CLI ====================

def main():
    parser = argparse.ArgumentParser(
        description="GSPO 训练 (Group Sequence Policy Optimization)"
    )
    parser.add_argument("--sft-model", type=str, default=None, help="SFT 模型路径")
    parser.add_argument("--data", type=str, default=None, help="训练数据路径（SFT 格式）")
    parser.add_argument("--output", type=str, default=None, help="模型输出目录")
    parser.add_argument("--group-size", type=int, default=None, help="每 prompt 采样数 G")
    parser.add_argument("--clip-epsilon", type=float, default=None, help="PPO-style 裁剪系数 ε")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--iterations", type=int, default=None, help="外层 on-policy 迭代轮数")
    parser.add_argument("--ref-update-interval", type=int, default=None, help="Reference model 更新间隔")
    parser.add_argument("--limit", type=int, default=None, help="限制 prompt 数量")
    parser.add_argument("--max-steps", type=int, default=None, help="最大步数（调试用）")
    parser.add_argument("--logging-steps", type=int, default=None, help="日志间隔")
    parser.add_argument("--use-4bit", action="store_true", help="启用 QLoRA 4-bit 量化")
    args = parser.parse_args()

    if args.logging_steps:
        GSPOConfig.logging_steps = args.logging_steps

    train(args)


if __name__ == "__main__":
    main()
