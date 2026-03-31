"""
训练配置集中管理
所有训练超参数、路径、格式等配置统一在此定义
"""
from pathlib import Path

# ==================== 路径配置 ====================

PROJECT_ROOT = Path(__file__).parent.parent.parent

# 训练数据目录
TRAINING_DATA_DIR = PROJECT_ROOT / "data" / "training"
SFT_DATA_DIR = TRAINING_DATA_DIR / "sft"
DPO_DATA_DIR = TRAINING_DATA_DIR / "dpo"

# 模型输出目录
MODEL_OUTPUT_DIR = PROJECT_ROOT / "models" / "finetuned"
SFT_OUTPUT_DIR = MODEL_OUTPUT_DIR / "sft"
DPO_OUTPUT_DIR = MODEL_OUTPUT_DIR / "dpo"
GRPO_OUTPUT_DIR = MODEL_OUTPUT_DIR / "grpo"
GSPO_OUTPUT_DIR = MODEL_OUTPUT_DIR / "gspo"

# 日志目录
LOG_DIR = PROJECT_ROOT / "logs" / "training"


# ==================== 基座模型配置 ====================

BASE_MODEL_NAME = "Qwen/Qwen3.5-0.8B"

# 本地模型缓存（如果已下载到本地）
LOCAL_MODEL_CACHE = PROJECT_ROOT / "models" / "base"


# ==================== SFT 训练配置 ====================

class SFTConfig:
    """SFT 微调配置"""

    # LoRA 配置
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: list = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    # 训练超参数
    num_epochs: int = 3
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"

    # 序列长度
    max_seq_length: int = 2048

    # 量化（显存不够时启用）
    use_4bit: bool = False  # QLoRA 4-bit 量化
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"

    # 日志
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100

    # 其他
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    seed: int = 42


# ==================== DPO 训练配置 ====================

class DPOConfig:
    """DPO 偏好训练配置"""

    # DPO 特有参数
    beta: float = 0.1  # KL 惩罚系数（越大越保守）

    # LoRA 配置（可以与 SFT 不同）
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    # 训练超参数（DPO lr 应比 SFT 低）
    num_epochs: int = 1
    learning_rate: float = 5e-5
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01

    # 序列长度
    max_prompt_length: int = 512
    max_length: int = 2048

    # 量化
    use_4bit: bool = False

    # 日志
    logging_steps: int = 5
    save_steps: int = 50
    eval_steps: int = 50

    # 其他
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    seed: int = 42


# ==================== GRPO 训练配置 ====================

class GRPOConfig:
    """GRPO (Group Relative Policy Optimization) 训练配置

    DeepSeek-R1 提出的 RL 算法，无需独立 reward model。
    通过同组内多个采样的相对优势来估计策略梯度。
    """

    # GRPO 特有参数
    group_size: int = 4           # 每个 prompt 采样的回答数
    kl_coef: float = 0.05         # KL 散度惩罚系数（防止偏离 SFT 太远）
    max_new_tokens: int = 512     # 生成最大 token 数

    # LoRA 配置
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    # 训练超参数（GRPO LR 比 DPO 更低）
    num_epochs: int = 1
    learning_rate: float = 1e-5
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01

    # 量化
    use_4bit: bool = False

    # 日志
    logging_steps: int = 5
    save_steps: int = 50

    # 其他
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    seed: int = 42


# ==================== GSPO 训练配置 ====================

class GSPOConfig:
    """GSPO (Group Sequence Policy Optimization) 训练配置

    Qwen3 提出的序列级 RL 优化算法。
    定义序列级别的重要性比率 s_i(θ)，在序列层面执行裁剪和优化。
    相较 GRPO 具有更高训练效率、更好稳定性（尤其 MoE）、更高精度容忍度。

    核心公式:
        s_i(θ) = exp(1/|y_i| * Σ_t log π_θ(y_t|...) / π_old(y_t|...))
        L = -E[min(s_i * A_i, clip(s_i, 1-ε, 1+ε) * A_i)]
    """

    # GSPO 特有参数
    group_size: int = 8               # 每个 prompt 采样的回答数 G
    clip_epsilon: float = 0.2         # PPO-style 裁剪系数 ε
    ref_update_interval: int = 10     # 每 N 步更新 reference model π_old
    max_new_tokens: int = 512         # 生成最大 token 数
    temperature: float = 0.8          # 采样温度
    num_iterations: int = 3           # 外层 on-policy 迭代轮数

    # LoRA 配置
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lora_target_modules: list = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ]

    # 训练超参数
    learning_rate: float = 5e-6       # GSPO 用较低的 LR
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0        # 梯度裁剪

    # 序列长度
    max_prompt_length: int = 512
    max_length: int = 2048

    # 量化
    use_4bit: bool = False

    # 日志
    logging_steps: int = 5
    save_steps: int = 50

    # 其他
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    seed: int = 42



# ==================== Reward 权重配置 ====================

class RewardConfig:
    """Reward 函数权重配置"""
    correctness_weight: float = 0.4
    grounding_weight: float = 0.3
    tool_selection_weight: float = 0.2
    readability_weight: float = 0.1


# ==================== 数据生成配置 ====================

class DataGenConfig:
    """数据生成配置"""

    # 每个 chunk 生成的 QA 数量
    qa_per_chunk: int = 3

    # DPO rejected 类型
    rejected_types: list = ["hallucination", "incomplete", "unstructured"]

    # 生成时的 API 参数
    api_temperature: float = 0.7
    api_max_tokens: int = 1024

    # 数据质量过滤
    min_question_length: int = 5
    max_question_length: int = 200
    min_answer_length: int = 20
    max_answer_length: int = 1500

    # API 调用延迟（秒），避免限流
    api_delay: float = 0.5


# ==================== 系统提示词 ====================

CUSTOMER_SERVICE_SYSTEM_PROMPT = (
    "你是一个专业的产品客服智能体，负责根据产品使用手册为用户解答问题。\n\n"
    "## 回答要求\n"
    "1. **严格基于参考资料**：所有回答必须来自提供的手册内容，绝不编造\n"
    "2. **结构化输出**：使用分点、分步骤的格式组织回答\n"
    "3. **详细具体**：提供完整的操作步骤、注意事项和安全提示\n"
    "4. **图片引用**：在需要配图的位置使用 <PIC> 标记\n"
    "5. **语言匹配**：中文提问用中文回答，英文提问用英文回答\n"
    "6. **诚实可靠**：信息不足时说明，建议联系人工客服\n"
)


# ==================== 确保目录存在 ====================

def ensure_training_dirs():
    """创建训练相关目录"""
    for dir_path in [
        TRAINING_DATA_DIR, SFT_DATA_DIR, DPO_DATA_DIR,
        MODEL_OUTPUT_DIR, SFT_OUTPUT_DIR, DPO_OUTPUT_DIR,
        GRPO_OUTPUT_DIR, GSPO_OUTPUT_DIR,
        LOG_DIR,
    ]:
        dir_path.mkdir(parents=True, exist_ok=True)
