"""
快速测试脚本
验证 LLM API 连接和知识库构建是否正常

使用方法：
    python -m src.test_setup
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger


def test_api_connection():
    """测试 LLM API 连接"""
    logger.info("=" * 50)
    logger.info("测试 1: LLM API 连接")
    logger.info("=" * 50)

    try:
        from src.llm.client import get_llm_client

        client = get_llm_client()
        response = client.chat(
            user_message="你好，请用一句话介绍你自己。",
            system_prompt="你是一个产品客服助手。",
            max_tokens=100,
        )
        logger.info(f"✅ API 连接成功！模型回复: {response}")
        return True
    except Exception as e:
        logger.error(f"❌ API 连接失败: {e}")
        return False


def test_manual_parser():
    """测试手册解析"""
    logger.info("\n" + "=" * 50)
    logger.info("测试 2: 手册解析")
    logger.info("=" * 50)

    try:
        from src.config import MANUAL_DIR
        from src.rag.manual_parser import ManualParser

        parser = ManualParser(chunk_size=512, chunk_overlap=64)

        # 只解析第一个手册文件做测试
        txt_files = sorted(MANUAL_DIR.glob("*.txt"))
        if not txt_files:
            logger.error("❌ 未找到手册文件")
            return False

        test_file = txt_files[0]
        chunks = parser.parse_manual(test_file)

        logger.info(f"✅ 解析成功！{test_file.name} → {len(chunks)} 个 chunks")
        if chunks:
            logger.info(f"  示例 chunk (前200字): {chunks[0].text[:200]}...")
            logger.info(f"  关联图片: {chunks[0].images}")
        return True
    except Exception as e:
        logger.error(f"❌ 手册解析失败: {e}")
        return False


def test_image_indexer():
    """测试图片索引"""
    logger.info("\n" + "=" * 50)
    logger.info("测试 3: 图片索引")
    logger.info("=" * 50)

    try:
        from src.config import IMAGE_DIR
        from src.rag.image_indexer import ImageIndexer

        indexer = ImageIndexer(IMAGE_DIR)
        index = indexer.build_index()

        logger.info(f"✅ 索引构建成功！共 {len(index)} 张图片")

        # 测试搜索
        results = indexer.find_images_by_product("空调")
        logger.info(f"  搜索「空调」相关图片: {len(results)} 张")
        return True
    except Exception as e:
        logger.error(f"❌ 图片索引失败: {e}")
        return False


def main():
    logger.info("🔧 开始环境验证...\n")

    results = {
        "API 连接": test_api_connection(),
        "手册解析": test_manual_parser(),
        "图片索引": test_image_indexer(),
    }

    logger.info("\n" + "=" * 50)
    logger.info("🏁 验证结果汇总")
    logger.info("=" * 50)
    for name, passed in results.items():
        status = "✅ 通过" if passed else "❌ 失败"
        logger.info(f"  {name}: {status}")

    all_passed = all(results.values())
    if all_passed:
        logger.info("\n🎉 所有测试通过！可以运行 python -m src.build_knowledge_base 构建知识库")
    else:
        logger.info("\n⚠️  部分测试失败，请检查上方错误信息")


if __name__ == "__main__":
    main()
