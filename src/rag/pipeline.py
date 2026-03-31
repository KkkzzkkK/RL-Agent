"""RAG 检索管线
整合向量检索 + BM25 关键词检索 + RRF 融合 + 意图路由 + 知识图谱，提供端到端的知识检索能力

核心流程：
  用户问题 → 意图路由 → 
    1. 售后规则问题 → 知识图谱推理
    2. 产品使用问题 → 向量检索 + BM25 检索 → RRF 融合排序 → Top-K 结果
    3. 通用客服问题 → 基础 LLM 回答
"""
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from loguru import logger

from src.rag.vector_store import VectorStore, RetrievalResult
from src.rag.manual_parser import ManualChunk
from src.rag.image_indexer import ImageIndexer
from src.config import (
    VECTOR_DB_DIR, VECTOR_DB_COLLECTION,
    KNOWLEDGE_BASE_DIR, IMAGE_DIR,
    TOP_K_RETRIEVAL, TOP_K_RERANK,
    GENERAL_CS_KEYWORDS,
    VECTOR_WEIGHT, BM25_WEIGHT, RRF_K,
    IMAGE_DESCRIPTIONS_FILE,
)


# 售后规则相关关键词（用于判断是否走知识图谱）
AFTERSALE_RULE_KEYWORDS = [
    # 退换货相关
    "退货", "退款", "换货", "退换", "能退", "能换", "可以退", "可以换",
    "7天", "七天", "无理由", "超过", "过了", "期限",
    # 特殊商品
    "内衣", "食品", "虚拟", "定制", "贴身",
    # 问题类型
    "质量问题", "假货", "发错", "少件", "漏发", "过期", "临期",
    # 维修保修
    "保修", "维修", "保修期", "质保", "免费维修", "收费",
    # 投诉赔偿
    "投诉", "赔偿", "假一赔三", "欺诈",
    # 运费
    "运费", "谁承担", "包邮",
]


class IntentRouter:
    """
    意图路由器

    将用户问题分为三大类：
    1. 售后规则问题（退换货政策、保修规则等）→ 走知识图谱推理
    2. 产品使用问题（操作说明、故障排查等）→ 走 RAG 检索
    3. 通用客服问题（简单咨询、问候等）→ 走基础 LLM
    """

    def classify(self, question: str) -> str:
        """
        意图分类

        Args:
            question: 用户问题

        Returns:
            "knowledge_graph" | "product_qa" | "general_cs"
        """
        # Step 1: 检查是否为售后规则问题（需要知识图谱精确推理）
        aftersale_hit = sum(1 for kw in AFTERSALE_RULE_KEYWORDS if kw in question)
        
        # 产品使用相关关键词
        product_keywords = [
            "如何", "怎么", "步骤", "操作", "安装", "设置", "清洁", "维护",
            "使用", "功能", "按键", "模式", "部件", "组件", "启动", "关闭",
            "说明书", "教程", "方法", "指南",
            "how", "what", "step", "install", "set", "clean", "use",
        ]
        has_product_intent = any(kw in question.lower() for kw in product_keywords)
        
        # 如果命中售后规则关键词，且不是在问产品使用方法
        if aftersale_hit >= 1 and not has_product_intent:
            # 进一步判断是否为规则类问题（需要明确判断的问题）
            rule_question_patterns = [
                "能退", "能换", "可以退", "可以换", "支持", "允许",
                "怎么办", "该怎么处理", "如何处理", "能不能",
                "多久", "几天", "期限", "超过", "过了",
            ]
            is_rule_question = any(p in question for p in rule_question_patterns)
            
            if is_rule_question or aftersale_hit >= 2:
                return "knowledge_graph"
        
        # Step 2: 检查是否包含产品使用意图
        if has_product_intent:
            return "product_qa"
        
        # Step 3: 检查是否为通用客服问题
        general_cs_hit = sum(1 for kw in GENERAL_CS_KEYWORDS if kw in question)
        if general_cs_hit >= 2:
            return "general_cs"
        
        # Step 4: 默认走 RAG（产品问答）
        return "product_qa"


class BM25Retriever:
    """
    BM25 关键词检索器

    基于 TF-IDF 的稀疏检索，擅长精确匹配关键词
    与向量检索互补：向量找语义相似，BM25 找关键词精确匹配
    """

    def __init__(self):
        self.corpus: List[str] = []
        self.chunks: List[ManualChunk] = []
        self._bm25 = None

    def build(self, chunks: List[ManualChunk]):
        """构建 BM25 索引"""
        from rank_bm25 import BM25Okapi

        self.chunks = chunks
        # 分词：中文按字分词 + 英文按空格分词
        self.corpus = [self._tokenize(chunk.text) for chunk in chunks]
        self._bm25 = BM25Okapi(self.corpus)
        logger.info(f"BM25 索引构建完成，共 {len(chunks)} 个文档")

    def search(self, query: str, top_k: int = 10) -> List[RetrievalResult]:
        """
        BM25 检索

        Args:
            query: 查询文本
            top_k: 返回数量

        Returns:
            检索结果列表
        """
        if not self._bm25:
            logger.warning("BM25 索引未构建")
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # 获取 top-k 索引
        top_indices = sorted(range(len(scores)),
                             key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] > 0:  # 只保留有分数的结果
                results.append(RetrievalResult(
                    chunk=self.chunks[idx],
                    score=float(scores[idx]),
                    rank=rank,
                ))
        return results

    def _tokenize(self, text: str) -> List[str]:
        """
        中英文混合分词：中文用 jieba，英文按空格
        """
        import jieba
        tokens = []
        # jieba 分词处理中文
        seg_list = jieba.lcut(text)
        for word in seg_list:
            word = word.strip()
            if not word:
                continue
            # 英文单词小写
            if re.match(r'^[a-zA-Z]+$', word):
                tokens.append(word.lower())
            # 中文词语（过滤单字停用词）
            elif re.match(r'^[\u4e00-\u9fff]+$', word) and len(word) > 1:
                tokens.append(word)
            # 数字保留
            elif re.match(r'^\d+$', word):
                tokens.append(word)
        return tokens


class RAGPipeline:
    """
    RAG 检索管线

    整合意图路由、向量检索、BM25 检索和图片索引，
    提供完整的知识检索 + 回答生成能力
    """

    def __init__(self):
        self.intent_router = IntentRouter()
        self.vector_store: Optional[VectorStore] = None
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.image_indexer: Optional[ImageIndexer] = None
        self._initialized = False

    def initialize(self):
        """加载知识库和各检索组件"""
        logger.info("初始化 RAG Pipeline...")

        # 1. 向量数据库
        self.vector_store = VectorStore(
            persist_dir=VECTOR_DB_DIR,
            collection_name=VECTOR_DB_COLLECTION
        )
        self.vector_store.initialize()

        # 2. 图片索引 + 描述
        img_index_path = KNOWLEDGE_BASE_DIR / "image_index.json"
        self.image_indexer = ImageIndexer(IMAGE_DIR)
        if img_index_path.exists():
            self.image_indexer.load_index(img_index_path)
        else:
            self.image_indexer.build_index()

        # 加载 VLM 生成的图片描述
        if IMAGE_DESCRIPTIONS_FILE.exists():
            self.image_indexer.load_descriptions(IMAGE_DESCRIPTIONS_FILE)

        # 3. BM25 索引：从 ChromaDB 加载全部文档构建
        self.bm25_retriever = BM25Retriever()
        self._build_bm25_index()

        self._initialized = True
        logger.info("RAG Pipeline 初始化完成")

    def _build_bm25_index(self):
        """从 ChromaDB 中读取全部文档构建 BM25 索引"""
        try:
            collection = self.vector_store._collection
            if not collection or collection.count() == 0:
                logger.warning("ChromaDB 为空，跳过 BM25 索引构建")
                return

            total = collection.count()
            logger.info(f"从 ChromaDB 加载 {total} 条文档构建 BM25 索引...")

            # 分批获取所有文档
            all_chunks = []
            batch_size = 500
            for offset in range(0, total, batch_size):
                result = collection.get(
                    offset=offset,
                    limit=batch_size,
                    include=["documents", "metadatas"],
                )
                for doc, meta in zip(result["documents"], result["metadatas"]):
                    images = meta.get("images", "").split(",") if meta.get("images") else []
                    chunk = ManualChunk(
                        text=doc,
                        manual_name=meta.get("manual_name", ""),
                        chunk_id=meta.get("chunk_id", 0),
                        section=meta.get("section", ""),
                        language=meta.get("language", "zh"),
                        images=[img for img in images if img],
                    )
                    all_chunks.append(chunk)

            self.bm25_retriever.build(all_chunks)
            logger.info(f"BM25 索引构建完成，共 {len(all_chunks)} 条文档")

        except Exception as e:
            logger.error(f"BM25 索引构建失败: {e}")
            logger.warning("将仅使用向量检索")

    def _rrf_fusion(
        self,
        vector_results: List[RetrievalResult],
        bm25_results: List[RetrievalResult],
    ) -> List[RetrievalResult]:
        """
        Reciprocal Rank Fusion (RRF) 融合两路检索结果

        公式：syncore(d) = Σ w_i / (k + rank_i)
        其中 k 是平滑常数，rank 是各路检索中的排名
        """
        # 以 (manual_name, chunk_id) 作为去重 key
        score_map: Dict[str, float] = {}
        chunk_map: Dict[str, RetrievalResult] = {}

        for rank, r in enumerate(vector_results):
            key = f"{r.chunk.manual_name}__{r.chunk.chunk_id}"
            rrf_score = VECTOR_WEIGHT / (RRF_K + rank + 1)
            score_map[key] = score_map.get(key, 0) + rrf_score
            if key not in chunk_map:
                chunk_map[key] = r

        for rank, r in enumerate(bm25_results):
            key = f"{r.chunk.manual_name}__{r.chunk.chunk_id}"
            rrf_score = BM25_WEIGHT / (RRF_K + rank + 1)
            score_map[key] = score_map.get(key, 0) + rrf_score
            if key not in chunk_map:
                chunk_map[key] = r

        # 按 RRF 分数排序
        sorted_keys = sorted(score_map.keys(), key=lambda k: score_map[k], reverse=True)

        fused_results = []
        for rank, key in enumerate(sorted_keys):
            original = chunk_map[key]
            fused_results.append(RetrievalResult(
                chunk=original.chunk,
                score=score_map[key],
                rank=rank,
            ))

        return fused_results

    def retrieve(self, question: str) -> Dict:
        """
        完整检索流程：意图路由 → 向量+BM25 混合检索 → RRF 融合 → Top-K

        Args:
            question: 用户问题

        Returns:
            {
                "intent": "general_cs" | "product_qa",
                "results": [RetrievalResult, ...],
                "context": str,
                "images": [str, ...],
            }
        """
        if not self._initialized:
            self.initialize()

        # Step 1: 意图识别
        intent = self.intent_router.classify(question)
        logger.info(f"意图识别: {intent} | 问题: {question[:60]}...")

        # Step 2: 通用客服问题 → 不需要 RAG
        if intent == "general_cs":
            return {
                "intent": intent,
                "results": [],
                "context": "",
                "images": [],
            }

        # Step 3: 双路检索
        # 3a. 向量检索
        vector_results = self.vector_store.search(
            query=question,
            top_k=TOP_K_RETRIEVAL,
        )
        logger.info(f"向量检索返回 {len(vector_results)} 条结果")

        # 3b. BM25 检索
        bm25_results = self.bm25_retriever.search(
            query=question,
            top_k=TOP_K_RETRIEVAL,
        )
        logger.info(f"BM25 检索返回 {len(bm25_results)} 条结果")

        # Step 4: RRF 融合 + 取 Top-K
        if bm25_results:
            fused_results = self._rrf_fusion(vector_results, bm25_results)
        else:
            fused_results = vector_results

        top_results = fused_results[:TOP_K_RERANK]
        logger.info(f"RRF 融合后取 Top-{TOP_K_RERANK}，实际 {len(top_results)} 条")

        # Step 5: 构建上下文
        context_parts = []
        all_images = []
        for i, result in enumerate(top_results):
            chunk = result.chunk
            header = f"[参考 {i+1}] 来源: {chunk.manual_name} | 章节: {chunk.section}"
            context_parts.append(f"{header}\n{chunk.text}")
            all_images.extend(chunk.images)

        # 去重图片
        unique_images = list(dict.fromkeys(all_images))

        # Step 6: 注入图片描述
        # 将关联图片的 VLM 描述追加到上下文，让 LLM 也能"看到"图片内容
        if unique_images and self.image_indexer:
            img_desc_parts = []
            for img_name in unique_images:
                info = self.image_indexer.index.get(img_name)
                if info and info.description:
                    img_desc_parts.append(
                        f"[图片说明: {img_name}] {info.description}"
                    )
            if img_desc_parts:
                context_parts.append(
                    "\n--- 关联图片说明 ---\n" +
                    "\n".join(img_desc_parts)
                )

        return {
            "intent": intent,
            "results": top_results,
            "context": "\n\n---\n\n".join(context_parts),
            "images": unique_images,
        }

    def answer(self, question: str) -> Dict:
        """
        完整的检索 + 回答流程

        Args:
            question: 用户问题

        Returns:
            {
                "answer": str,     # 回答文本
                "images": [str],   # 引用的图片
                "sources": [str],  # 参考来源
                "intent": str,     # 问题意图
                "rule_result": dict | None,  # 知识图谱推理结果（仅 knowledge_graph 意图）
            }
        """
        from src.llm.client import get_llm_client

        # 检索
        retrieval = self.retrieve(question)

        # ====== 知识图谱路径：售后规则推理 ======
        if retrieval["intent"] == "knowledge_graph":
            return self._answer_with_knowledge_graph(question)

        # ====== 通用客服路径 ======
        if retrieval["intent"] == "general_cs":
            llm = get_llm_client()
            answer = llm.chat(
                user_message=question,
                system_prompt=(
                    "你是一个专业友善的电商客服。请基于常识和客服经验回答用户问题。\n"
                    "要求：回答要具体、有操作建议、语气亲切专业。\n"
                    "不要编造具体的政策细节（如具体天数、金额），可以给出一般性建议。"
                ),
            )
            return {
                "answer": answer,
                "images": [],
                "sources": ["通用客服知识"],
                "intent": "general_cs",
                "rule_result": None,
            }

        # ====== RAG 路径：产品使用问题 ======
        if not retrieval["context"]:
            return {
                "answer": "抱歉，未在产品手册中找到相关信息，请提供更多细节或联系人工客服。",
                "images": [],
                "sources": [],
                "intent": "product_qa",
                "rule_result": None,
            }

        llm = get_llm_client()
        answer = llm.chat_with_context(
            question=question,
            context=retrieval["context"],
            images=retrieval["images"],
        )

        # 提取来源
        sources = list(set(
            f"{r.chunk.manual_name} - {r.chunk.section}"
            for r in retrieval["results"]
        ))

        return {
            "answer": answer,
            "images": retrieval["images"],
            "sources": sources,
            "intent": "product_qa",
            "rule_result": None,
        }

    def _answer_with_knowledge_graph(self, question: str) -> Dict:
        """
        使用知识图谱回答售后规则问题

        Args:
            question: 用户问题

        Returns:
            回答结果字典
        """
        from src.kg.rule_engine import get_rule_engine

        rule_engine = get_rule_engine()
        result = rule_engine.query(question)

        # 生成自然语言回答
        answer = result.to_answer()

        # 添加友好的开头和结尾
        if result.allowed:
            prefix = "您好，感谢您的咨询！\n\n"
        else:
            prefix = "您好，非常抱歉给您带来不便。\n\n"

        suffix = "\n\n如您还有其他问题，可以继续咨询或联系人工客服。"

        full_answer = prefix + answer + suffix

        logger.info(
            f"知识图谱推理: 规则={result.rule_name}, "
            f"结果={'\u5141\u8bb8' if result.allowed else '\u4e0d\u5141\u8bb8'}"
        )

        return {
            "answer": full_answer,
            "images": [],
            "sources": [f"售后规则: {result.rule_name}"],
            "intent": "knowledge_graph",
            "rule_result": result.to_dict(),
        }


# ==================== 单例 ====================

_pipeline: Optional[RAGPipeline] = None

def get_rag_pipeline() -> RAGPipeline:
    """获取 RAG Pipeline 单例"""
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
        _pipeline.initialize()
    return _pipeline
