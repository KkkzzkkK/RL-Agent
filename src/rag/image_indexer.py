"""
图片索引管理器
建立并管理产品插图的索引，支持图片与手册内容的关联查询
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Set
from dataclasses import dataclass, field
from loguru import logger


@dataclass
class ImageInfo:
    """图片信息数据结构"""
    filename: str              # 文件名（含扩展名）
    basename: str              # 文件名（不含扩展名）
    file_path: str             # 完整文件路径
    product_category: str      # 产品类别（从文件名推断）
    manual_id: str = ""        # 关联的手册 ID
    description: str = ""      # 图片描述（后续由 VLM 生成）
    related_chunks: List[int] = field(default_factory=list)  # 关联的 chunk IDs


class ImageIndexer:
    """
    图片索引管理器

    功能：
    1. 扫描插图目录，建立图片文件清单
    2. 从文件名推断图片所属产品类别
    3. 建立图片名 → 图片信息的映射
    4. 支持根据产品类别/关键词查找相关图片
    """

    # 产品文件名前缀 → 中文产品名称的映射
    PRODUCT_MAPPING = {
        "Blower": "吹风机",
        "Boat": "摩托艇",
        "Camera": "相机",
        "Dish_washer": "洗碗机",
        "Security_Camera": "安防摄像头",
        "air_conditioner": "空调",
        "air_fryer": "空气炸锅",
        "drill0": "电钻",
        "eReader": "电子阅读器",
        "earphones": "耳机",
        "exercise_bikes": "健身单车",
        "fax": "传真机",
        "fitness_trackers": "健身追踪器",
        "fridge": "冰箱",
        "function_keyboard": "功能键盘",
        "generator": "发电机",
        "hybrid_instant_camera": "混合即时相机",
        "jetski": "摩托艇",
        "landline": "固定电话",
        "lawn_mower": "割草机",
        "multi-use_pressure_cooker_and_air_fryer": "多功能压力锅",
        "oven": "烤箱",
        "pump": "水泵",
        "rideon_motorcycle": "儿童电动摩托车",
        "snowmobile": "雪地摩托",
        "television0": "电视",
        "thermostat": "温控器",
        "toothbrush0": "电动牙刷",
        "vr": "VR头显",
        "washing_machine1": "洗衣机",
        # ManualXX 系列属于英文汇总手册的各章节
    }

    # Manual ID → 产品名映射（根据英文手册内容推断）
    MANUAL_ID_MAPPING = {
        "Manual01": "空气炸锅",
        "Manual02": "摩托艇",
        "Manual03": "咖啡机",
        "Manual04": "摩托艇",
        "Manual05": "摩托艇",
        "Manual06": "摩托艇",
        "Manual07": "相机",
        "Manual08": "摩托艇",
        "Manual09": "主板",
        "Manual10": "主板",
        "Manual11": "洗衣机",
        "Manual12": "蓝牙激光鼠标",
        "Manual13": "儿童电动摩托车",
        "Manual14": "割草机",
        "Manual15": "固定电话",
        "Manual16": "健身追踪器",
        "Manual17": "相机",
        "Manual18": "混合即时相机",
        "Manual19": "摩托艇",
        "Manual20": "雪地摩托",
        "Manual21": "电视",
        "Manual22": "电动牙刷",
        "Manual23": "摩托艇",
        "Manual24": "烤箱",
        "Manual25": "摩托艇",
        "Manual26": "VR头显",
        "Manual27": "蒸汽清洁机",
        "Manual28": "功能键盘",
        "Manual29": "电子阅读器",
        "Manual30": "人体工学椅",
        "Manual31": "水泵",
        "Manual32": "空气净化器",
        "Manual33": "多功能压力锅",
        "Manual34": "洗碗机",
        "Manual35": "耳机",
        "Manual36": "安防摄像头",
        "Manual37": "传真机",
        "Manual38": "烧烤炉",
        "Manual39": "可编程温控器",
        "Manual40": "发电机",
    }

    def __init__(self, image_dir: Path):
        """
        初始化图片索引管理器

        Args:
            image_dir: 插图目录路径
        """
        self.image_dir = image_dir
        self.index: Dict[str, ImageInfo] = {}  # basename → ImageInfo

    def build_index(self) -> Dict[str, ImageInfo]:
        """
        扫描插图目录并构建索引

        Returns:
            图片索引字典 {basename: ImageInfo}
        """
        logger.info(f"正在扫描插图目录: {self.image_dir}")

        image_files = []
        for ext in ["*.png", "*.jpg", "*.jpeg"]:
            image_files.extend(self.image_dir.glob(ext))

        logger.info(f"找到 {len(image_files)} 张图片")

        for img_path in sorted(image_files):
            basename = img_path.stem  # 去掉扩展名
            product_category = self._infer_product_category(basename)
            manual_id = self._extract_manual_id(basename)

            info = ImageInfo(
                filename=img_path.name,
                basename=basename,
                file_path=str(img_path),
                product_category=product_category,
                manual_id=manual_id,
            )
            self.index[basename] = info

        # 统计各产品类别的图片数量
        categories = {}
        for info in self.index.values():
            cat = info.product_category
            categories[cat] = categories.get(cat, 0) + 1

        logger.info(f"索引构建完成，共 {len(self.index)} 张图片，"
                     f"覆盖 {len(categories)} 个产品类别")
        for cat, count in sorted(categories.items(), key=lambda x: -x[1])[:10]:
            logger.info(f"  {cat}: {count} 张")

        return self.index

    def find_images_by_product(self, product_name: str) -> List[ImageInfo]:
        """
        根据产品名称查找相关图片

        Args:
            product_name: 产品名称（中文或英文前缀）

        Returns:
            匹配的图片信息列表
        """
        results = []
        product_name_lower = product_name.lower()

        for info in self.index.values():
            if (product_name_lower in info.product_category.lower()
                    or product_name_lower in info.basename.lower()):
                results.append(info)

        return results

    def find_images_by_names(self, image_names: List[str]) -> List[ImageInfo]:
        """
        根据图片名称列表查找图片信息

        Args:
            image_names: 图片名称列表（basename，不含扩展名）

        Returns:
            匹配的图片信息列表
        """
        results = []
        for name in image_names:
            if name in self.index:
                results.append(self.index[name])
        return results

    def get_image_path(self, basename: str) -> Optional[str]:
        """根据 basename 获取图片完整路径"""
        if basename in self.index:
            return self.index[basename].file_path
        return None

    def _infer_product_category(self, basename: str) -> str:
        """
        从图片文件名推断产品类别

        Args:
            basename: 图片文件名（不含扩展名）

        Returns:
            产品类别名称
        """
        # 先检查 ManualXX 格式
        manual_match = self._extract_manual_id(basename)
        if manual_match and manual_match in self.MANUAL_ID_MAPPING:
            return self.MANUAL_ID_MAPPING[manual_match]

        # 检查其他产品前缀
        for prefix, category in self.PRODUCT_MAPPING.items():
            if basename.startswith(prefix):
                return category

        return "未分类"

    def _extract_manual_id(self, basename: str) -> str:
        """从文件名提取 Manual ID（如 Manual01）"""
        import re
        match = re.match(r'(Manual\d+)', basename)
        return match.group(1) if match else ""

    def save_index(self, output_path: Path):
        """将索引保存为 JSON 文件"""
        data = {}
        for basename, info in self.index.items():
            data[basename] = {
                "filename": info.filename,
                "file_path": info.file_path,
                "product_category": info.product_category,
                "manual_id": info.manual_id,
                "description": info.description,
            }
        output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                encoding="utf-8")
        logger.info(f"索引已保存到: {output_path}")

    def load_index(self, index_path: Path):
        """从 JSON 文件加载索引"""
        data = json.loads(index_path.read_text(encoding="utf-8"))
        for basename, info_dict in data.items():
            self.index[basename] = ImageInfo(
                filename=info_dict["filename"],
                basename=basename,
                file_path=info_dict["file_path"],
                product_category=info_dict["product_category"],
                manual_id=info_dict.get("manual_id", ""),
                description=info_dict.get("description", ""),
            )
        logger.info(f"从 {index_path} 加载了 {len(self.index)} 条图片索引")

    def load_descriptions(self, desc_path: Path):
        """
        从图片描述 JSON 文件加载描述，合并到已有索引中

        Args:
            desc_path: image_descriptions.json 路径
        """
        if not desc_path.exists():
            logger.warning(f"图片描述文件不存在: {desc_path}")
            return

        data = json.loads(desc_path.read_text(encoding="utf-8"))
        merged = 0
        for basename, description in data.items():
            if basename in self.index:
                self.index[basename].description = description
                merged += 1

        logger.info(
            f"从 {desc_path.name} 加载了 {len(data)} 条描述，"
            f"成功匹配 {merged} 条到索引"
        )

