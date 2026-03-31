"""
图片描述生成器
使用 VLM（视觉语言模型）批量为手册插图生成结构化文字描述

功能：
1. 遍历插图目录，为每张图片调用 VLM 生成描述
2. 结合图片所属 chunk 的上下文，生成更贴合手册语境的描述
3. 支持断点续传（已生成的描述自动跳过）
4. 结果保存为 JSON 缓存文件

使用方法：
    python -m src.rag.image_describer [--max-images N]
"""

import json
import base64
import time
import sys
from pathlib import Path
from typing import Dict, Optional, List
from loguru import logger


class ImageDescriber:
    """
    图片描述生成器

    通过硅基流动 API 调用 Qwen2.5-VL 视觉语言模型，
    为每张产品手册插图生成结构化的文字描述。
    """

    def __init__(
        self,
        image_dir: Path,
        output_path: Path,
        max_images: Optional[int] = None,
        chunk_context: Optional[Dict[str, str]] = None,
    ):
        """
        初始化

        Args:
            image_dir: 插图目录路径
            output_path: 描述 JSON 输出路径
            max_images: 最大处理图片数（None 表示全部）
            chunk_context: {图片basename: 关联chunk文本} 上下文映射
        """
        self.image_dir = image_dir
        self.output_path = output_path
        self.max_images = max_images
        self.chunk_context = chunk_context or {}
        self.descriptions: Dict[str, str] = {}

        # 加载已有缓存（断点续传）
        self._load_cache()

    def generate_all_descriptions(self):
        """
        批量生成所有图片的描述

        已有缓存的图片会自动跳过，支持断点续传。
        """
        from src.config import VLM_BATCH_DELAY

        # 收集所有图片文件
        image_files = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            image_files.extend(self.image_dir.glob(ext))
        image_files = sorted(image_files)

        if self.max_images:
            image_files = image_files[:self.max_images]

        total = len(image_files)
        cached = sum(1 for f in image_files if f.stem in self.descriptions)
        todo = total - cached

        logger.info(f"图片描述生成: 共 {total} 张, 已缓存 {cached} 张, 待处理 {todo} 张")

        if todo == 0:
            logger.info("所有图片已有描述缓存，跳过生成")
            return

        processed = 0
        failed = 0
        for i, img_path in enumerate(image_files):
            basename = img_path.stem

            # 跳过已有描述的图片
            if basename in self.descriptions:
                continue

            # 获取上下文
            context = self.chunk_context.get(basename, "")

            try:
                description = self._describe_image(img_path, context)
                self.descriptions[basename] = description
                processed += 1

                if processed % 10 == 0 or processed == todo:
                    logger.info(
                        f"  进度: {processed}/{todo} "
                        f"(总 {cached + processed}/{total})"
                    )
                    # 每 10 张保存一次缓存
                    self._save_cache()

                # API 限速
                time.sleep(VLM_BATCH_DELAY)

            except Exception as e:
                failed += 1
                logger.error(f"  ❌ {basename} 描述生成失败: {e}")
                # 失败后等待更长时间
                time.sleep(VLM_BATCH_DELAY * 3)

        # 最终保存
        self._save_cache()
        logger.info(
            f"图片描述生成完成: 成功 {processed} 张, 失败 {failed} 张, "
            f"总缓存 {len(self.descriptions)} 条"
        )

    def _describe_image(self, image_path: Path, context: str = "") -> str:
        """
        调用 VLM 为单张图片生成描述

        Args:
            image_path: 图片文件路径
            context: 图片所在章节的上下文文本

        Returns:
            图片描述文本
        """
        from openai import OpenAI
        from src.config import (
            API_KEY, API_BASE_URL, VLM_MODEL,
            LLM_TEMPERATURE, VLM_MAX_DESCRIPTION_TOKENS,
        )

        client = OpenAI(api_key=API_KEY, base_url=API_BASE_URL)

        # 图片转 base64 data URI
        data_uri = self._image_to_base64(image_path)

        # 构建 prompt
        prompt = self._build_prompt(context, image_path.stem)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": data_uri}
                    },
                    {
                        "type": "text",
                        "text": prompt
                    }
                ]
            }
        ]

        response = client.chat.completions.create(
            model=VLM_MODEL,
            messages=messages,
            temperature=LLM_TEMPERATURE,
            max_tokens=VLM_MAX_DESCRIPTION_TOKENS,
        )

        result = response.choices[0].message.content.strip()
        return result

    def _build_prompt(self, context: str, basename: str) -> str:
        """
        构建 VLM 描述 prompt

        带上下文的 prompt 能生成更精确、贴合手册语境的描述。

        Args:
            context: 图片关联的手册文本上下文
            basename: 图片文件名（不含扩展名）

        Returns:
            完整 prompt 文本
        """
        base_prompt = (
            "请详细描述这张产品手册插图的内容。要求：\n"
            "1. 说明图中展示了什么产品或部件\n"
            "2. 描述图中标注的文字、数字、箭头指示\n"
            "3. 如果是操作步骤图，说明展示了什么操作\n"
            "4. 如果有安全警告标志，请特别指出\n"
            "5. 用简洁准确的中文描述，100-200 字以内\n"
        )

        if context:
            base_prompt += (
                f"\n以下是这张图片在手册中出现位置的上下文，"
                f"请结合上下文让描述更准确：\n"
                f"---\n{context[:500]}\n---\n"
            )

        return base_prompt

    def _image_to_base64(self, image_path: Path) -> str:
        """
        将图片文件转为 base64 data URI

        Args:
            image_path: 图片文件路径

        Returns:
            data:image/{ext};base64,{data} 格式的 URI
        """
        suffix = image_path.suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
        }
        mime = mime_map.get(suffix, "image/png")

        with open(image_path, "rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")

        return f"data:{mime};base64,{encoded}"

    def _load_cache(self):
        """从 JSON 文件加载已有的描述缓存"""
        if self.output_path.exists():
            try:
                data = json.loads(
                    self.output_path.read_text(encoding="utf-8")
                )
                self.descriptions = data
                logger.info(f"从缓存加载了 {len(data)} 条图片描述")
            except Exception as e:
                logger.warning(f"缓存加载失败，将重新生成: {e}")
                self.descriptions = {}

    def _save_cache(self):
        """将描述保存为 JSON 缓存文件"""
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_path.write_text(
            json.dumps(self.descriptions, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def build_chunk_context(manual_dir: Path) -> Dict[str, str]:
    """
    构建 {图片basename: 关联chunk文本} 的上下文映射

    从所有手册中解析 chunks，提取每张图片出现位置的文本上下文。

    Args:
        manual_dir: 手册目录

    Returns:
        {图片basename: 上下文文本}
    """
    from src.rag.manual_parser import ManualParser
    from src.config import CHUNK_SIZE, CHUNK_OVERLAP

    parser = ManualParser(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = parser.parse_all_manuals(manual_dir)

    context_map: Dict[str, str] = {}
    for chunk in chunks:
        for img_name in chunk.images:
            # 用第一次出现的 chunk 文本作为上下文（通常最相关）
            if img_name not in context_map:
                context_map[img_name] = chunk.text

    logger.info(f"构建图片上下文映射: {len(context_map)} 张图片有关联 chunk")
    return context_map


# ==================== 命令行入口 ====================


def main():
    """命令行: python -m src.rag.image_describer [--max-images N]"""
    import argparse

    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

    from src.config import (
        IMAGE_DIR, IMAGE_DESCRIPTIONS_FILE,
        MANUAL_DIR, ensure_dirs,
    )

    arg_parser = argparse.ArgumentParser(
        description="VLM 批量图片描述生成工具"
    )
    arg_parser.add_argument(
        "--max-images", type=int, default=None,
        help="最大处理图片数（用于测试）"
    )
    arg_parser.add_argument(
        "--no-context", action="store_true",
        help="不使用 chunk 上下文（更快但描述可能不够精确）"
    )
    args = arg_parser.parse_args()

    ensure_dirs()

    # 构建上下文映射
    chunk_context = {}
    if not args.no_context:
        logger.info("正在构建图片上下文映射...")
        chunk_context = build_chunk_context(MANUAL_DIR)

    # 生成描述
    describer = ImageDescriber(
        image_dir=IMAGE_DIR,
        output_path=IMAGE_DESCRIPTIONS_FILE,
        max_images=args.max_images,
        chunk_context=chunk_context,
    )
    describer.generate_all_descriptions()


if __name__ == "__main__":
    main()
