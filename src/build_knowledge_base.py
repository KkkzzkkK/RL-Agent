"""
知识库构建脚本
一键执行：解析手册 → 构建图片索引 → 向量化入库

使用方法：
    python -m src.build_knowledge_base

可选参数：
    --clear    清空已有知识库后重新构建
    --stats    仅显示知识库统计信息
"""
import sys
import argparse
import shutil
from pathlib import Path
from loguru import logger

# 添加项目根目录到 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import (
    MANUAL_DIR, IMAGE_DIR, KNOWLEDGE_BASE_DIR,
    VECTOR_DB_DIR, VECTOR_DB_COLLECTION,
    CHUNK_SIZE, CHUNK_OVERLAP,
    IMAGE_DESCRIPTIONS_FILE,
    ensure_dirs
)
from src.rag.manual_parser import ManualParser
from src.rag.image_indexer import ImageIndexer
from src.rag.vector_store import VectorStore
from src.rag.image_describer import ImageDescriber, build_chunk_context


def build_knowledge_base(
    clear: bool = False,
    skip_vlm: bool = False,
    vlm_only: bool = False,
    max_vlm_images: int = None,
):
    """
    构建完整知识库

    流程：
    1. 创建必要目录
    2. 解析所有手册文本 → 生成 chunks
    2.5 VLM 批量生成图片描述（可选）
    3. 构建图片索引
    4. 将 chunks 向量化并存入 ChromaDB
    """
    logger.info("=" * 60)
    logger.info("开始构建知识库")
    logger.info("=" * 60)

    # Step 0: 确保目录存在
    ensure_dirs()

    # Step 1: 解析手册
    logger.info("\n📖 Step 1: 解析产品手册")
    parser = ManualParser(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = parser.parse_all_manuals(MANUAL_DIR)

    if not chunks:
        logger.error("未解析到任何 chunks，请检查手册目录")
        return

    # 统计信息
    manual_stats = {}
    for chunk in chunks:
        name = chunk.manual_name
        if name not in manual_stats:
            manual_stats[name] = {"chunks": 0, "images": 0, "chars": 0}
        manual_stats[name]["chunks"] += 1
        manual_stats[name]["images"] += len(chunk.images)
        manual_stats[name]["chars"] += len(chunk.text)

    logger.info(f"\n手册解析统计：")
    logger.info(f"{'手册名':<20} {'Chunks':>8} {'图片引用':>8} {'总字符数':>10}")
    logger.info("-" * 50)
    for name, stats in sorted(manual_stats.items()):
        logger.info(f"{name:<20} {stats['chunks']:>8} "
                     f"{stats['images']:>8} {stats['chars']:>10}")

    # Step 2: 构建图片索引
    logger.info("\n🖼️  Step 2: 构建图片索引")
    img_indexer = ImageIndexer(IMAGE_DIR)
    img_indexer.build_index()
    img_index_path = KNOWLEDGE_BASE_DIR / "image_index.json"
    img_indexer.save_index(img_index_path)

    # Step 2.5: VLM 图片描述生成
    if not skip_vlm:
        logger.info("\n🤖 Step 2.5: VLM 图片描述生成")
        logger.info("正在构建图片上下文映射...")
        chunk_context = build_chunk_context(MANUAL_DIR)

        describer = ImageDescriber(
            image_dir=IMAGE_DIR,
            output_path=IMAGE_DESCRIPTIONS_FILE,
            max_images=max_vlm_images,
            chunk_context=chunk_context,
        )
        describer.generate_all_descriptions()
    else:
        logger.info("\n⏭️  Step 2.5: 跳过 VLM 图片描述生成 (--skip-vlm)")

    if vlm_only:
        logger.info("\n✅ VLM 描述生成完成 (--vlm-only 模式，跳过向量化)")
        return

    # Step 3: 向量化入库
    logger.info("\n🔢 Step 3: 向量化并入库 ChromaDB")

    if clear and VECTOR_DB_DIR.exists():
        logger.info("清空已有知识库目录...")
        shutil.rmtree(VECTOR_DB_DIR)

    vector_store = VectorStore(
        persist_dir=VECTOR_DB_DIR,
        collection_name=VECTOR_DB_COLLECTION
    )
    vector_store.initialize()

    vector_store.add_chunks(chunks)

    # 输出最终统计
    db_stats = vector_store.get_stats()
    logger.info("\n" + "=" * 60)
    logger.info("✅ 知识库构建完成！")
    logger.info(f"  文本 Chunks: {len(chunks)}")
    logger.info(f"  图片索引:    {len(img_indexer.index)} 张")
    logger.info(f"  向量数据库:  {db_stats['total_records']} 条记录")
    if IMAGE_DESCRIPTIONS_FILE.exists():
        import json
        desc_count = len(json.loads(
            IMAGE_DESCRIPTIONS_FILE.read_text(encoding='utf-8')
        ))
        logger.info(f"  图片描述:    {desc_count} 条")
    logger.info(f"  存储位置:    {KNOWLEDGE_BASE_DIR}")
    logger.info("=" * 60)


def show_stats():
    """显示知识库统计信息"""
    logger.info("知识库统计信息：")

    # 检查图片索引
    img_index_path = KNOWLEDGE_BASE_DIR / "image_index.json"
    if img_index_path.exists():
        img_indexer = ImageIndexer(IMAGE_DIR)
        img_indexer.load_index(img_index_path)
        logger.info(f"  图片索引: {len(img_indexer.index)} 张")
    else:
        logger.info("  图片索引: 未构建")

    # 检查向量数据库
    if VECTOR_DB_DIR.exists():
        vector_store = VectorStore(
            persist_dir=VECTOR_DB_DIR,
            collection_name=VECTOR_DB_COLLECTION
        )
        vector_store.initialize()
        stats = vector_store.get_stats()
        logger.info(f"  向量数据库: {stats['total_records']} 条记录")
    else:
        logger.info("  向量数据库: 未构建")


def main():
    """命令行入口"""
    arg_parser = argparse.ArgumentParser(description="知识库构建工具")
    arg_parser.add_argument("--clear", action="store_true",
                            help="清空已有知识库后重新构建")
    arg_parser.add_argument("--stats", action="store_true",
                            help="仅显示知识库统计信息")
    arg_parser.add_argument("--skip-vlm", action="store_true",
                            help="跳过 VLM 图片描述生成（使用已有缓存）")
    arg_parser.add_argument("--vlm-only", action="store_true",
                            help="仅执行 VLM 图片描述生成，跳过向量化")
    arg_parser.add_argument("--max-vlm-images", type=int, default=None,
                            help="VLM 最大处理图片数（用于测试）")
    args = arg_parser.parse_args()

    if args.stats:
        show_stats()
    else:
        build_knowledge_base(
            clear=args.clear,
            skip_vlm=args.skip_vlm,
            vlm_only=args.vlm_only,
            max_vlm_images=args.max_vlm_images,
        )


if __name__ == "__main__":
    main()
