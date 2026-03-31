"""
向量数据库管理器
负责文本 Embedding 向量化和向量数据库的构建、检索

使用 DashScope 的 text-embedding-v3 模型进行中英文 Embedding，
通过 OpenAI 兼容接口调用，无需本地 GPU
"""
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
from loguru import logger

from src.rag.manual_parser import ManualChunk
from src.config import API_KEY, API_BASE_URL, DASHSCOPE_EMBEDDING_MODEL


@dataclass
class RetrievalResult:
    """检索结果数据结构"""
    chunk: ManualChunk          # 对应的文本块
    score: float                # 相似度得分
    rank: int                   # 排名


class DashScopeEmbeddingFunction:
    """
    DashScope Embedding 函数（ChromaDB 自定义 Embedding）

    通过 OpenAI 兼容接口调用 DashScope 的 text-embedding-v3 模型，
    支持中英文，向量维度 1024
    """

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)
        self.model = DASHSCOPE_EMBEDDING_MODEL
        logger.info(f"Embedding 模型: {self.model} (通过 DashScope API)")

    def __call__(self, input: List[str]) -> List[List[float]]:
        """
        ChromaDB 要求的接口：接收文本列表，返回向量列表

        DashScope text-embedding-v3 单次最多支持 6 条文本，
        所以需要分批调用
        """
        # 兼容调用方误传单字符串的情况，统一归一化为字符串列表
        if isinstance(input, str):
            texts = [input]
        else:
            texts = ["" if t is None else str(t) for t in input]

        all_embeddings = []
        batch_size = 6  # DashScope 限制

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=batch,
                )
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
            except Exception as batch_error:
                # 某些 OpenAI 兼容服务仅接受单条字符串输入，逐条重试并保留原错误上下文
                try:
                    for text in batch:
                        single_resp = self.client.embeddings.create(
                            model=self.model,
                            input=text,
                        )
                        all_embeddings.append(single_resp.data[0].embedding)
                except Exception as single_error:
                    logger.error(
                        f"Embedding 调用失败 (batch {i//batch_size}) | "
                        f"batch_error={batch_error} | single_error={single_error}"
                    )
                    raise RuntimeError(
                        "Embedding 调用失败，请检查 API_BASE_URL、模型名和请求输入格式。"
                    ) from single_error

        return all_embeddings

    def embed_query(self, input) -> List[List[float]]:
        """
        兼容 Chroma 查询路径：部分版本会优先调用 embed_query。
        返回类型保持为 Embeddings（二位列表），与 Chroma 协议一致。
        """
        if isinstance(input, str):
            return self.__call__([input])
        return self.__call__(input)


class VectorStore:
    """
    向量数据库管理器

    功能：
    1. 将 ManualChunk 文本通过 DashScope API 向量化
    2. 存入 ChromaDB 向量数据库
    3. 提供向量相似度检索
    4. 支持增量更新和持久化
    """

    def __init__(self, persist_dir: Path, collection_name: str = "product_manuals"):
        """
        初始化向量数据库

        Args:
            persist_dir: 数据库持久化目录
            collection_name: 集合名称
        """
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self._client = None
        self._collection = None
        self._embedding_fn = None
        self._chunks_map: Dict[str, ManualChunk] = {}  # doc_id → chunk 映射

    def initialize(self):
        """
        初始化 ChromaDB 客户端、Embedding 函数和集合
        """
        try:
            import chromadb
            from chromadb.config import Settings
        except ImportError:
            raise ImportError("请安装 chromadb: pip install chromadb")

        # ChromaDB 0.5.0 在部分 Windows 场景下会把 max_seq_id 作为 INTEGER 读取，
        # 但内部 _decode_seq_id 按 bytes 处理，触发 TypeError: object of type 'int' has no len()
        if getattr(chromadb, "__version__", "") == "0.5.0":
            raise RuntimeError(
                "检测到 chromadb==0.5.0。该版本存在已知兼容问题，"
                "请升级到 >=0.5.4 且 <0.6.0，并清理旧的 knowledge_base/chroma_db 后重建知识库。"
            )

        self.persist_dir.mkdir(parents=True, exist_ok=True)

        # 初始化 DashScope Embedding
        self._embedding_fn = DashScopeEmbeddingFunction()

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False)
        )

        # 获取或创建集合，指定自定义 Embedding 函数
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "产品手册知识库"},
            embedding_function=self._embedding_fn,
        )

        logger.info(f"ChromaDB 初始化完成，集合 '{self.collection_name}' "
                     f"当前有 {self._collection.count()} 条记录")

    def add_chunks(self, chunks: List[ManualChunk], batch_size: int = 20):
        """
        将 ManualChunk 列表添加到向量数据库

        通过 DashScope Embedding API 进行向量化后存入 ChromaDB

        Args:
            chunks: 待添加的文本块列表
            batch_size: 每批处理的 chunk 数量（考虑 API 限速，建议 ≤20）
        """
        if not self._collection:
            self.initialize()

        logger.info(f"开始向量化并入库 {len(chunks)} 个 chunks "
                     f"(通过 DashScope Embedding API)...")

        total_added = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            doc_ids = []
            documents = []
            metadatas = []

            for chunk in batch:
                doc_id = f"{chunk.manual_name}_chunk_{chunk.chunk_id}"
                doc_ids.append(doc_id)
                documents.append(chunk.text)
                metadatas.append({
                    "manual_name": chunk.manual_name,
                    "section": chunk.section,
                    "language": chunk.language,
                    "chunk_id": chunk.chunk_id,
                    "images": ",".join(chunk.images) if chunk.images else "",
                })
                self._chunks_map[doc_id] = chunk

            try:
                # ChromaDB 会调用我们自定义的 DashScopeEmbeddingFunction
                # 自动通过 API 获取向量
                self._collection.add(
                    ids=doc_ids,
                    documents=documents,
                    metadatas=metadatas,
                )
                total_added += len(batch)
                if total_added % 100 == 0 or total_added == len(chunks):
                    logger.info(f"  已入库: {total_added}/{len(chunks)}")
            except Exception as e:
                logger.error(f"  入库批次 {i//batch_size} 失败: {e}")

        logger.info(f"=== 入库完成：共添加 {total_added} 条记录 ===")
        logger.info(f"数据库总记录数: {self._collection.count()}")

    def search(self, query: str, top_k: int = 10,
               filter_dict: Optional[Dict] = None) -> List[RetrievalResult]:
        """
        向量相似度检索

        查询文本也会通过 DashScope API 向量化，然后在 ChromaDB 中检索

        Args:
            query: 查询文本
            top_k: 返回的最大结果数
            filter_dict: 过滤条件（如按手册名过滤）

        Returns:
            检索结果列表，按相似度降序排列
        """
        if not self._collection:
            self.initialize()

        try:
            results = self._collection.query(
                query_texts=[query],
                n_results=top_k,
                where=filter_dict,
            )
        except Exception as e:
            logger.error(f"检索失败: {e}")
            return []

        # 解析结果
        retrieval_results = []
        if results and results['ids'] and results['ids'][0]:
            for rank, (doc_id, document, metadata, distance) in enumerate(zip(
                results['ids'][0],
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0],
            )):
                # 尝试从缓存获取完整 chunk，否则重建
                if doc_id in self._chunks_map:
                    chunk = self._chunks_map[doc_id]
                else:
                    images = metadata.get("images", "").split(",") if metadata.get("images") else []
                    chunk = ManualChunk(
                        text=document,
                        manual_name=metadata.get("manual_name", ""),
                        chunk_id=metadata.get("chunk_id", 0),
                        section=metadata.get("section", ""),
                        language=metadata.get("language", "zh"),
                        images=[img for img in images if img],
                    )

                # ChromaDB 返回的是距离（越小越好），转换为相似度
                score = 1.0 / (1.0 + distance)

                retrieval_results.append(RetrievalResult(
                    chunk=chunk,
                    score=score,
                    rank=rank,
                ))

        return retrieval_results

    def get_stats(self) -> Dict:
        """获取数据库统计信息"""
        if not self._collection:
            self.initialize()

        return {
            "collection_name": self.collection_name,
            "total_records": self._collection.count(),
            "persist_dir": str(self.persist_dir),
        }

    def clear(self):
        """清空向量数据库"""
        if self._client:
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._embedding_fn,
            )
            self._chunks_map.clear()
            logger.info("向量数据库已清空")
