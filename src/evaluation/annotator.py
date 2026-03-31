"""
评测数据标注工具
用于人工标注评测数据集，支持交互式标注和批量导入

功能：
1. 从问题列表加载待标注数据
2. 交互式标注：问题分类、期望意图、期望来源、关键词
3. 保存为标准评测数据集格式
4. 支持增量标注（跳过已标注数据）

使用方法：
    # 交互式标注模式
    python -m src.evaluation.annotator --interactive

    # 从 CSV 批量导入并自动分类
    python -m src.evaluation.annotator --import question_public.csv --limit 50

    # 查看标注进度
    python -m src.evaluation.annotator --stats
"""

import sys
import json
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, asdict, field
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import PROJECT_ROOT


# ==================== 数据结构 ====================

@dataclass
class EvalSample:
    """评测样本"""
    id: int
    question: str
    category: str  # "product_qa" | "general_cs" | "knowledge_graph"
    expected_intent: str  # 期望的意图分类
    expected_sources: List[str] = field(default_factory=list)  # 期望命中的手册关键词
    expected_keywords: List[str] = field(default_factory=list)  # 期望回答包含的关键词
    ground_truth_answer: str = ""  # 标准答案（可选）
    difficulty: str = "medium"  # 难度：easy, medium, hard
    notes: str = ""  # 标注备注

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ==================== 分类关键词 ====================

# 知识图谱问题关键词（售后规则类）
KG_KEYWORDS = [
    "退货", "退款", "换货", "退换", "能退", "能换", "可以退", "可以换",
    "7天", "七天", "无理由", "超过", "过了", "期限",
    "内衣", "食品", "虚拟", "定制", "贴身",
    "质量问题", "假货", "发错", "少件", "漏发", "过期", "临期",
    "保修", "维修", "保修期", "质保", "免费维修", "收费",
    "投诉", "赔偿", "假一赔三", "欺诈",
    "运费", "谁承担", "包邮",
]

# 产品使用问题关键词
PRODUCT_KEYWORDS = [
    "如何", "怎么", "步骤", "操作", "安装", "设置", "清洁", "维护",
    "使用", "功能", "按键", "模式", "部件", "组件", "启动", "关闭",
    "说明书", "教程", "方法", "指南",
    "不工作", "故障", "不出水", "不制冷", "不加热",
    "how", "what", "step", "install", "set", "clean", "use",
]

# 通用客服问题关键词
GENERAL_CS_KEYWORDS = [
    "发票", "快递", "物流", "配送", "运输",
    "客服", "人工", "电话", "联系",
]


class Annotator:
    """评测数据标注器"""

    def __init__(self, output_path: Path = None):
        """
        初始化标注器

        Args:
            output_path: 输出文件路径，默认为 eval_dataset.json
        """
        self.output_path = output_path or PROJECT_ROOT / "eval_dataset.json"
        self.samples: List[EvalSample] = []
        self._load_existing()

    def _load_existing(self):
        """加载已有的评测数据"""
        if self.output_path.exists():
            with open(self.output_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data:
                sample = EvalSample(
                    id=item["id"],
                    question=item["question"],
                    category=item.get("category", "product_qa"),
                    expected_intent=item.get("expected_intent", "product_qa"),
                    expected_sources=item.get("expected_sources", []),
                    expected_keywords=item.get("expected_keywords", []),
                    ground_truth_answer=item.get("ground_truth_answer", ""),
                    difficulty=item.get("difficulty", "medium"),
                    notes=item.get("notes", ""),
                )
                self.samples.append(sample)
            logger.info(f"加载已有评测数据: {len(self.samples)} 条")

    def save(self):
        """保存评测数据"""
        data = [s.to_dict() for s in self.samples]
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"评测数据已保存: {self.output_path} ({len(data)} 条)")

    def auto_classify(self, question: str) -> str:
        """
        自动分类问题

        Args:
            question: 用户问题

        Returns:
            分类结果: "knowledge_graph" | "product_qa" | "general_cs"
        """
        # 统计各类关键词命中数
        kg_hits = sum(1 for kw in KG_KEYWORDS if kw in question)
        product_hits = sum(1 for kw in PRODUCT_KEYWORDS if kw in question.lower())
        cs_hits = sum(1 for kw in GENERAL_CS_KEYWORDS if kw in question)

        # 判断规则问题
        rule_patterns = ["能退", "能换", "可以退", "可以换", "支持", "允许", "怎么办"]
        is_rule_question = any(p in question for p in rule_patterns)

        if kg_hits >= 1 and is_rule_question and not product_hits:
            return "knowledge_graph"
        elif product_hits >= 1:
            return "product_qa"
        elif cs_hits >= 2 or kg_hits >= 2:
            return "general_cs"
        else:
            return "product_qa"

    def import_from_csv(
        self,
        csv_path: Path,
        limit: Optional[int] = None,
        skip_existing: bool = True,
    ) -> int:
        """
        从 CSV 导入问题并自动分类

        Args:
            csv_path: CSV 文件路径
            limit: 最大导入数量
            skip_existing: 是否跳过已有 ID

        Returns:
            新增数量
        """
        existing_ids = {s.id for s in self.samples}
        added = 0

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if limit and added >= limit:
                    break

                qid = int(row["id"])
                if skip_existing and qid in existing_ids:
                    continue

                question = row["question"].strip().strip('"')
                category = self.auto_classify(question)

                sample = EvalSample(
                    id=qid,
                    question=question,
                    category=category,
                    expected_intent=category,
                    expected_sources=[],
                    expected_keywords=[],
                )
                self.samples.append(sample)
                added += 1

        self.samples.sort(key=lambda s: s.id)
        logger.info(f"从 CSV 导入 {added} 条新数据")
        return added

    def interactive_annotate(self, sample_id: int = None):
        """
        交互式标注

        Args:
            sample_id: 指定标注的样本 ID，None 表示标注下一个未完成的
        """
        # 找到待标注样本
        if sample_id:
            samples_to_annotate = [s for s in self.samples if s.id == sample_id]
        else:
            # 找没有 ground_truth_answer 的样本
            samples_to_annotate = [s for s in self.samples if not s.ground_truth_answer]

        if not samples_to_annotate:
            print("没有待标注的样本！")
            return

        for sample in samples_to_annotate:
            print("\n" + "=" * 60)
            print(f"ID: {sample.id}")
            print(f"问题: {sample.question}")
            print(f"当前分类: {sample.category}")
            print("=" * 60)

            # 分类
            print("\n分类选项: 1=knowledge_graph, 2=product_qa, 3=general_cs, Enter=保持现有")
            choice = input("选择分类: ").strip()
            if choice == "1":
                sample.category = "knowledge_graph"
                sample.expected_intent = "knowledge_graph"
            elif choice == "2":
                sample.category = "product_qa"
                sample.expected_intent = "product_qa"
            elif choice == "3":
                sample.category = "general_cs"
                sample.expected_intent = "general_cs"

            # 期望来源
            if sample.category == "product_qa":
                sources = input("期望来源手册关键词 (逗号分隔，如 '空调,冰箱'): ").strip()
                if sources:
                    sample.expected_sources = [s.strip() for s in sources.split(",")]

            # 期望关键词
            keywords = input("期望回答关键词 (逗号分隔): ").strip()
            if keywords:
                sample.expected_keywords = [k.strip() for k in keywords.split(",")]

            # 标准答案
            print("输入标准答案 (多行输入，空行结束):")
            answer_lines = []
            while True:
                line = input()
                if not line:
                    break
                answer_lines.append(line)
            if answer_lines:
                sample.ground_truth_answer = "\n".join(answer_lines)

            # 难度
            diff = input("难度 (1=easy, 2=medium, 3=hard, Enter=medium): ").strip()
            if diff == "1":
                sample.difficulty = "easy"
            elif diff == "3":
                sample.difficulty = "hard"
            else:
                sample.difficulty = "medium"

            # 保存
            self.save()
            print(f"\n✓ 样本 {sample.id} 标注完成并保存")

            # 继续？
            cont = input("\n继续标注下一个？(y/n): ").strip().lower()
            if cont != "y":
                break

    def get_stats(self) -> Dict[str, Any]:
        """获取标注统计"""
        total = len(self.samples)
        by_category = {}
        annotated = 0

        for s in self.samples:
            by_category[s.category] = by_category.get(s.category, 0) + 1
            if s.ground_truth_answer:
                annotated += 1

        return {
            "total": total,
            "annotated": annotated,
            "pending": total - annotated,
            "by_category": by_category,
        }

    def add_sample(self, sample: EvalSample):
        """添加单个样本"""
        # 检查 ID 是否已存在
        existing_ids = {s.id for s in self.samples}
        if sample.id in existing_ids:
            # 更新已有样本
            for i, s in enumerate(self.samples):
                if s.id == sample.id:
                    self.samples[i] = sample
                    break
        else:
            self.samples.append(sample)
        self.samples.sort(key=lambda s: s.id)


def main():
    parser = argparse.ArgumentParser(description="评测数据标注工具")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="交互式标注模式")
    parser.add_argument("--import", dest="import_csv", type=str,
                        help="从 CSV 导入问题")
    parser.add_argument("--limit", type=int, default=None,
                        help="导入数量限制")
    parser.add_argument("--stats", action="store_true",
                        help="显示标注统计")
    parser.add_argument("--output", type=str, default=None,
                        help="输出文件路径")
    parser.add_argument("--sample-id", type=int, default=None,
                        help="指定标注的样本 ID")

    args = parser.parse_args()

    output_path = Path(args.output) if args.output else None
    annotator = Annotator(output_path)

    if args.import_csv:
        annotator.import_from_csv(
            Path(args.import_csv),
            limit=args.limit,
        )
        annotator.save()

    if args.stats:
        stats = annotator.get_stats()
        print("\n📊 标注统计")
        print("=" * 40)
        print(f"总样本数: {stats['total']}")
        print(f"已标注:   {stats['annotated']}")
        print(f"待标注:   {stats['pending']}")
        print("\n按分类统计:")
        for cat, count in stats["by_category"].items():
            print(f"  {cat}: {count}")

    if args.interactive:
        annotator.interactive_annotate(args.sample_id)


if __name__ == "__main__":
    main()
