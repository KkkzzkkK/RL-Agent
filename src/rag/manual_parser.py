"""
手册文本处理器
负责解析产品手册 txt 文件，按语义段落切分为 chunks，并提取图片引用关系

手册文件格式：
    ["文本内容（含 \\n 换行和 <PIC> 图片标记）", ["image1", "image2", ...]]

    文本中的 <PIC> 标记按出现顺序对应图片列表中的图片
    文本中的 # 标记表示章节标题
"""
import re
import json
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class ManualChunk:
    """
    手册文本块数据结构

    每个 chunk 包含一段手册内容及其元数据，用于后续向量化和检索
    """
    text: str                             # 文本内容
    manual_name: str                      # 来源手册名称（如 "空调手册"）
    chunk_id: int                         # 在该手册中的序号
    section: str = ""                     # 所属章节标题
    language: str = "zh"                  # 语言（zh/en）
    images: List[str] = field(default_factory=list)  # 关联的图片文件名列表
    metadata: Dict = field(default_factory=dict)     # 额外元数据


class ManualParser:
    """
    手册解析器

    功能：
    1. 解析手册 JSON 格式 ["text", ["img1", "img2", ...]]
    2. 将 <PIC> 标记映射为对应的图片文件名
    3. 按 # 章节标题切分为语义段落
    4. 将段落进一步切分为固定大小的 chunks
    5. 每个 chunk 关联其所引用的图片
    """

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 64):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def parse_manual(self, file_path: Path) -> List[ManualChunk]:
        """解析单个手册文件"""
        manual_name = file_path.stem
        logger.info(f"正在解析手册: {manual_name}")

        raw = file_path.read_text(encoding="utf-8").strip()

        # === Step 1: 解析 JSON 格式 ===
        text, image_list = self._parse_json_format(raw)

        if not text:
            logger.warning(f"  {manual_name}: 未解析到文本内容")
            return []

        # === Step 2: 语言检测 ===
        language = self._detect_language(text)
        logger.info(f"  语言: {language} | 图片: {len(image_list)} 张")

        # === Step 3: 将 <PIC> 替换为实际图片名 ===
        text_with_images, pic_positions = self._replace_pic_markers(
            text, image_list
        )

        # === Step 4: 按 # 标题切分章节 ===
        sections = self._split_into_sections(text_with_images)
        logger.info(f"  检测到 {len(sections)} 个章节")

        # === Step 5: 按固定大小切分 chunks ===
        chunks = []
        chunk_id = 0
        for section_title, section_text in sections:
            section_chunks = self._split_into_chunks(section_text)
            for chunk_text in section_chunks:
                # 提取该 chunk 中引用的图片
                images = self._extract_images_from_chunk(chunk_text)

                chunk = ManualChunk(
                    text=chunk_text.strip(),
                    manual_name=manual_name,
                    chunk_id=chunk_id,
                    section=section_title,
                    language=language,
                    images=images,
                    metadata={
                        "source_file": str(file_path),
                    }
                )
                chunks.append(chunk)
                chunk_id += 1

        total_images = sum(len(c.images) for c in chunks)
        logger.info(f"  生成 {len(chunks)} 个 chunks，关联 {total_images} 张图片")
        return chunks

    def parse_all_manuals(self, manual_dir: Path) -> List[ManualChunk]:
        """解析目录下所有手册文件"""
        all_chunks = []
        txt_files = sorted(manual_dir.glob("*.txt"))

        if not txt_files:
            logger.warning(f"未在 {manual_dir} 找到任何 txt 文件")
            return all_chunks

        logger.info(f"找到 {len(txt_files)} 个手册文件")

        for file_path in txt_files:
            try:
                chunks = self.parse_manual(file_path)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"解析 {file_path.name} 失败: {e}")

        logger.info(f"=== 解析完成：共 {len(all_chunks)} 个 chunks ===")
        return all_chunks

    # ==================== 内部方法 ====================

    def _parse_json_format(self, raw: str) -> Tuple[str, List[str]]:
        """
        解析手册的 JSON 格式

        格式: ["text content", ["img1", "img2", ...]]
        返回: (text, image_list)
        """
        try:
            data = json.loads(raw)
            if isinstance(data, list) and len(data) == 2:
                text = data[0]
                image_list = data[1] if isinstance(data[1], list) else []
                return text, image_list
        except json.JSONDecodeError:
            pass

        # 如果不是标准 JSON，当作纯文本处理
        logger.warning("  非标准 JSON 格式，当作纯文本处理")
        return raw, []

    def _detect_language(self, text: str) -> str:
        """通过中文字符占比判断语言"""
        sample = text[:3000]
        chinese = len(re.findall(r'[\u4e00-\u9fff]', sample))
        total = max(len(sample), 1)
        return "zh" if chinese / total > 0.1 else "en"

    def _replace_pic_markers(
        self, text: str, image_list: List[str]
    ) -> Tuple[str, List[Tuple[int, str]]]:
        """
        将文本中的 <PIC> 标记替换为 [IMG:图片名] 格式

        <PIC> 按出现顺序对应 image_list 中的图片

        Returns:
            (替换后的文本, [(位置, 图片名), ...])
        """
        pic_positions = []
        img_idx = 0

        def replace_pic(match):
            nonlocal img_idx
            if img_idx < len(image_list):
                img_name = image_list[img_idx]
                img_idx += 1
                pic_positions.append((match.start(), img_name))
                return f"[IMG:{img_name}]"
            else:
                img_idx += 1
                return "[IMG:unknown]"

        result = re.sub(r'<PIC>', replace_pic, text)
        return result, pic_positions

    def _split_into_sections(self, text: str) -> List[Tuple[str, str]]:
        """
        按 # 标题切分章节

        Returns:
            [(section_title, section_text), ...]
        """
        # 按 # 开头的行分割
        lines = text.split('\n')
        sections = []
        current_title = "概述"
        current_lines = []

        for line in lines:
            stripped = line.strip()
            # 检测章节标题（以 # 开头）
            if stripped.startswith('#'):
                # 保存前一个 section
                if current_lines:
                    text_block = '\n'.join(current_lines).strip()
                    if text_block:
                        sections.append((current_title, text_block))

                # 提取新标题（去掉 # 号）
                current_title = stripped.lstrip('#').strip()
                current_lines = []
            else:
                current_lines.append(line)

        # 保存最后一个 section
        if current_lines:
            text_block = '\n'.join(current_lines).strip()
            if text_block:
                sections.append((current_title, text_block))

        if not sections:
            sections = [("全文", text)]

        return sections

    def _split_into_chunks(self, text: str) -> List[str]:
        """
        将文本按固定大小切分为 chunks（带重叠）

        在自然断句处切分，保持语义完整性
        """
        if len(text) <= self.chunk_size:
            return [text] if text.strip() else []

        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # 在 chunk 末尾找最佳切分点
            if end < len(text):
                best_break = -1
                search_start = start + self.chunk_size // 2
                for sep in ['\n\n', '\n', '。', '.', '！', '!', '？', '?', '；', ';']:
                    pos = text.rfind(sep, search_start, end)
                    if pos > best_break:
                        best_break = pos
                if best_break > start:
                    end = best_break + 1

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            start = end - self.chunk_overlap
            if start >= len(text):
                break

        return chunks

    def _extract_images_from_chunk(self, text: str) -> List[str]:
        """从 chunk 文本中提取 [IMG:xxx] 引用的图片名"""
        images = re.findall(r'\[IMG:([^\]]+)\]', text)
        return [img for img in images if img != "unknown"]
