"""
项目全局配置文件
管理 API Key、模型参数、路径等核心配置
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

# ==================== 路径配置 ====================

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 手册文件目录
MANUAL_DIR = PROJECT_ROOT / "手册"

# 插图目录
IMAGE_DIR = MANUAL_DIR / "插图"

# 知识库存储目录（向量数据库等）
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge_base"

# 题目文件
QUESTION_FILE = PROJECT_ROOT / "question_public.csv"

# 提交文件输出目录
OUTPUT_DIR = PROJECT_ROOT / "output"


# ==================== OpenAI 兼容 API 配置 ====================

# API Key（从环境变量读取，DashScope 兼容 OpenAI 格式）
API_KEY = os.getenv("DASHSCOPE_API_KEY", "")

# OpenAI 兼容的 Base URL（阿里云百炼 DashScope）
API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 统一使用多模态模型，同时支持文本对话和图片理解
# LLM 模型（文本对话，复用 VLM 多模态模型）
LLM_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"

# VLM 模型（多模态图文理解，与 LLM 使用同一模型）
VLM_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"  # 统一多模态模型，本地可部署

# LLM 生成参数
LLM_TEMPERATURE = 0.3       # 较低温度保证回答稳定性
LLM_MAX_TOKENS = 2048       # 最大输出 token 数
LLM_TOP_P = 0.8


# ==================== Embedding 配置 ====================

# Embedding 模型（支持中英文）
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"

# 本地 Embedding 缓存目录
EMBEDDING_CACHE_DIR = PROJECT_ROOT / "models" / "embeddings"

# DashScope Embedding（备选，无需 GPU）
DASHSCOPE_EMBEDDING_MODEL = "BAAI/bge-m3"


# ==================== RAG 配置 ====================

# 文本切分参数
CHUNK_SIZE = 512            # 每个 chunk 的字符数
CHUNK_OVERLAP = 64          # chunk 之间的重叠字符数
SEPARATORS = ["\n\n", "\n", "。", ".", "！", "!", "？", "?", "；", ";"]

# 检索参数
TOP_K_RETRIEVAL = 10        # 初次检索返回的文档数
TOP_K_RERANK = 5            # Reranker 后保留的文档数
SIMILARITY_THRESHOLD = 0.3  # 向量相似度阈值

# 混合检索权重（RRF 融合）
VECTOR_WEIGHT = 0.6         # 向量检索权重
BM25_WEIGHT = 0.4           # BM25 检索权重
RRF_K = 60                  # RRF 常数（越大越平滑）

# 向量数据库
VECTOR_DB_DIR = KNOWLEDGE_BASE_DIR / "chroma_db"
VECTOR_DB_COLLECTION = "product_manuals"

# 图片描述缓存文件
IMAGE_DESCRIPTIONS_FILE = KNOWLEDGE_BASE_DIR / "image_descriptions.json"

# VLM 图片描述生成参数
VLM_BATCH_DELAY = 1.0            # 每次 VLM 调用间隔（秒），防止 429
VLM_MAX_DESCRIPTION_TOKENS = 512 # 图片描述最大 token 数


# ==================== 本地微调模型配置 ====================

# 是否使用本地微调模型（替代 API 调用）
USE_LOCAL_MODEL = False

# 本地微调模型路径（DPO 优化后的模型）
LOCAL_MODEL_PATH = PROJECT_ROOT / "models" / "finetuned" / "dpo"

# 训练数据目录
TRAINING_DATA_DIR = PROJECT_ROOT / "data" / "training"


# ==================== 通用客服配置 ====================

# 通用客服问题的关键词（用于意图路由）
GENERAL_CS_KEYWORDS = [
    "退货", "退款", "换货", "退换", "发票", "运费", "快递", "物流",
    "投诉", "售后", "维修", "保修", "质量", "包装", "破损", "缺件",
    "补发", "取消订单", "优惠券", "以旧换新", "上门安装", "试用",
    "虚假宣传", "假货", "二手", "翻新", "临期", "过期",
    # 英文客服关键词
    "refund", "return", "exchange", "shipping", "delivery", "complaint",
    "warranty", "invoice", "cancel", "damaged", "defective", "replacement",
]


# ==================== 确保必要目录存在 ====================

def ensure_dirs():
    """创建项目运行所需的目录"""
    for dir_path in [KNOWLEDGE_BASE_DIR, VECTOR_DB_DIR, OUTPUT_DIR,
                     EMBEDDING_CACHE_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
