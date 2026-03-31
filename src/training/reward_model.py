"""多维度 Reward 计算模块

用于 DPO 训练数据质量评估 和 端到端评测
包括：Grounding、工具选择、规则准确率、图片相关性、可读性、综合 Reward

"""
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from loguru import logger


@dataclass
class RewardScore:
    """Reward 评分结果"""
    correctness: float = 0.0      # 正确性 (0-1)
    grounding: float = 0.0        # 基于参考资料程度 (0-1)
    tool_selection: float = 0.0   # 工具选择正确性 (0/1)
    rule_accuracy: float = 0.0    # 售后规则判断正确性 (0-1) [新增]
    image_relevance: float = 0.0  # 图片引用相关性 (0-1) [新增]
    readability: float = 0.0      # 可读性 (0-1)
    composite: float = 0.0        # 综合分数 (0-1)
    details: str = ""             # 评分细节


class GroundingScorer:
    """
    Grounding 评分器

    评估回答是否基于给定的参考资料（context），而非编造。
    使用关键词 overlap + ROUGE-L 近似计算。

    面试讲法：
    "我们设计了基于 token overlap 和 ROUGE-L 的 grounding 评分，
     衡量模型回答与参考资料的信息一致性，有效检测幻觉。"
    """

    def score(self, answer: str, context: str) -> float:
        """
        计算 grounding 分数

        Args:
            answer: 模型回答
            context: 参考资料

        Returns:
            0-1 之间的 grounding 分数
        """
        if not context or not answer:
            return 0.0

        # 方法1：关键词 overlap
        overlap_score = self._keyword_overlap(answer, context)

        # 方法2：ROUGE-L（最长公共子序列）
        rouge_score = self._rouge_l(answer, context)

        # 加权平均
        return 0.4 * overlap_score + 0.6 * rouge_score

    def _keyword_overlap(self, answer: str, context: str) -> float:
        """关键词重叠率"""
        answer_tokens = set(self._tokenize(answer))
        context_tokens = set(self._tokenize(context))

        if not answer_tokens:
            return 0.0

        overlap = answer_tokens & context_tokens
        # 回答中有多少 token 能在 context 中找到
        return len(overlap) / len(answer_tokens)

    def _rouge_l(self, answer: str, context: str) -> float:
        """ROUGE-L 近似计算（最长公共子序列比率）"""
        answer_tokens = self._tokenize(answer)
        context_tokens = self._tokenize(context)

        if not answer_tokens or not context_tokens:
            return 0.0

        # LCS 长度
        lcs_len = self._lcs_length(answer_tokens, context_tokens)

        # Precision & Recall
        precision = lcs_len / len(answer_tokens) if answer_tokens else 0
        recall = lcs_len / len(context_tokens) if context_tokens else 0

        # F1
        if precision + recall == 0:
            return 0.0
        f1 = 2 * precision * recall / (precision + recall)
        return f1

    def _lcs_length(self, a: List[str], b: List[str]) -> int:
        """最长公共子序列长度（优化：限制长度避免过慢）"""
        # 截断防止 O(n*m) 太慢
        a = a[:200]
        b = b[:500]

        m, n = len(a), len(b)
        # 空间优化的 LCS
        prev = [0] * (n + 1)
        for i in range(1, m + 1):
            curr = [0] * (n + 1)
            for j in range(1, n + 1):
                if a[i - 1] == b[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(curr[j - 1], prev[j])
            prev = curr
        return prev[n]

    def _tokenize(self, text: str) -> List[str]:
        """简单分词：中文单字 + 英文单词"""
        tokens = []
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                tokens.append(char)
            elif char.isalpha():
                if tokens and tokens[-1].isalpha():
                    tokens[-1] += char.lower()
                else:
                    tokens.append(char.lower())
            elif char.isdigit():
                if tokens and tokens[-1].isdigit():
                    tokens[-1] += char
                else:
                    tokens.append(char)
        return [t for t in tokens if len(t) > 1 or '\u4e00' <= t <= '\u9fff']


class ToolSelectionScorer:
    """
    工具选择评分器

    判断模型是否选择了正确的工具（knowledge_graph / product_qa / general_cs）

    三分类路由：
    - knowledge_graph: 售后规则问题，需要精确推理
    - product_qa: 产品使用问题，走 RAG 检索
    - general_cs: 通用客服问题

    面试讲法：
    "我们定义了基于规则的三分类工具选择标注器，将其作为 reward 信号
     的一部分，引导模型学会在不同场景中选择合适的处理策略。"
    """

    # 知识图谱关键词（售后规则类）
    KNOWLEDGE_GRAPH_KEYWORDS = [
        "能退", "能换", "退换", "退货", "换货", "退款", "能不能退",
        "七天无理由", "无理由退换", "质量问题", "过期", "变质",
        "发票", "保修", "保修期", "维修政策", "理赔", "补偿",
        "贴身", "内衣", "食品", "虚拟商品", "定制", "生鲜",
        "运费险", "包邮", "运费谁出", "怎么赔", "申请售后",
    ]

    # 产品操作关键词（RAG 检索类）
    PRODUCT_KEYWORDS = [
        "如何", "怎么用", "怎么操作", "步骤", "操作方法", "使用方法",
        "安装", "设置", "清洁", "维护", "保养", "故障", "报错",
        "使用", "功能", "按键", "模式", "部件", "组件", "启动", "关闭",
        "充电", "连接", "拆卸", "组装", "调节", "说明书", "教程",
        "how", "what", "step", "install", "set", "clean", "use",
        "start", "charge", "connect", "remove", "adjust",
    ]

    # 通用客服关键词
    GENERAL_KEYWORDS = [
        "投诉", "差评", "态度", "服务", "客服", "联系方式", "电话",
        "快递", "物流", "配送", "发货", "到货", "催单", "取消订单",
        "地址", "修改", "优惠券", "促销", "活动", "会员",
        "shipping", "delivery", "contact", "phone", "address",
    ]

    def score(self, question: str, predicted_tool: str) -> float:
        """
        评估工具选择正确性

        Args:
            question: 用户问题
            predicted_tool: 预测的工具 "knowledge_graph" | "product_qa" | "general_cs"

        Returns:
            0 或 1
        """
        expected = self.classify(question)
        return 1.0 if predicted_tool == expected else 0.0

    def classify(self, question: str) -> str:
        """规则分类：问题应该走 knowledge_graph / product_qa / general_cs"""
        q_lower = question.lower()

        kg_hits = sum(1 for kw in self.KNOWLEDGE_GRAPH_KEYWORDS if kw in question)
        product_hits = sum(1 for kw in self.PRODUCT_KEYWORDS if kw in q_lower)
        general_hits = sum(1 for kw in self.GENERAL_KEYWORDS if kw in question)

        # 优先级：知识图谱 > 产品问答 > 通用客服
        if kg_hits >= 1:
            return "knowledge_graph"
        elif product_hits >= 1:
            return "product_qa"
        elif general_hits >= 1:
            return "general_cs"
        else:
            return "product_qa"  # 默认走 RAG


class RuleAccuracyScorer:
    """
    售后规则准确率评分器

    评估模型在售后规则类问题上的判断是否正确
    核心逻辑：提取回答中的关键判断，与标准答案关键词对比

    面试讲法：
    "对于售后规则类问题，我们设计了专门的规则准确率评分器，
     通过提取回答中的关键判断（允许/不允许、退款/换货等），
     与知识图谱推理结果进行对比，计算一致性分数。"
    """

    # 正向判断词（允许售后）
    POSITIVE_KEYWORDS = [
        "可以", "允许", "支持", "能够", "能退", "能换", "可退", "可换",
        "申请退款", "申请换货", "申请退货", "办理退款", "办理换货",
        "符合条件", "满足条件", "在范围内", "有效期内",
    ]

    # 负向判断词（不允许售后）
    NEGATIVE_KEYWORDS = [
        "不可以", "不允许", "不支持", "无法", "不能退", "不能换",
        "不可退", "不可换", "拒绝", "不符合", "不满足", "超出",
        "不在范围", "已过期", "超过期限", "无理由退换除外",
        "贴身用品", "定制商品", "虚拟商品", "食品不退",
    ]

    def score(
        self,
        answer: str,
        expected_keywords: List[str] = None,
        expected_polarity: str = None,
    ) -> float:
        """
        评估规则判断准确性

        Args:
            answer: 模型回答
            expected_keywords: 期望包含的关键词列表
            expected_polarity: 期望的判断方向 "positive" | "negative" | None

        Returns:
            0-1 之间的准确率分数
        """
        if not answer:
            return 0.0

        scores = []

        # 1. 关键词覆盖率
        if expected_keywords:
            found = sum(1 for kw in expected_keywords if kw in answer)
            keyword_score = found / len(expected_keywords)
            scores.append(keyword_score)

        # 2. 极性判断一致性
        if expected_polarity:
            actual_polarity = self._detect_polarity(answer)
            polarity_score = 1.0 if actual_polarity == expected_polarity else 0.0
            scores.append(polarity_score)

        # 3. 规则解释完整性（是否包含原因说明）
        has_reason = any(w in answer for w in ["因为", "由于", "根据", "按照", "依据", "规定"])
        scores.append(0.8 if has_reason else 0.3)

        if not scores:
            return 0.5  # 无法评估时返回中性分数

        return sum(scores) / len(scores)

    def _detect_polarity(self, answer: str) -> str:
        """检测回答的判断方向"""
        pos_hits = sum(1 for kw in self.POSITIVE_KEYWORDS if kw in answer)
        neg_hits = sum(1 for kw in self.NEGATIVE_KEYWORDS if kw in answer)

        if neg_hits > pos_hits:
            return "negative"
        elif pos_hits > neg_hits:
            return "positive"
        else:
            return "neutral"


class ImageRelevanceScorer:
    """
    图片引用相关性评分器

    评估模型回答中引用的图片是否与问题相关

    面试讲法：
    "对于多模态场景，我们设计了图片相关性评分器，
     通过检测回答中的图片引用标记(PIC)，
     并与问题关键词进行匹配，评估图片引用的合理性。"
    """

    def score(
        self,
        answer: str,
        question: str,
        available_images: List[Dict] = None,
    ) -> float:
        """
        评估图片引用相关性

        Args:
            answer: 模型回答
            question: 用户问题
            available_images: 可用图片列表 [{"id": str, "description": str, "keywords": []}]

        Returns:
            0-1 之间的相关性分数
        """
        # 提取回答中的图片引用
        import re
        pic_refs = re.findall(r'\[PIC:(\w+)\]|\[图片[：:]([^\]]+)\]', answer)

        if not pic_refs:
            # 没有引用图片
            # 检查是否应该引用图片（问题中是否提到视觉相关）
            visual_keywords = ["怎么看", "在哪里", "图示", "示意图", "按钮", "指示灯", "图片", "外观"]
            should_have_pic = any(kw in question for kw in visual_keywords)
            return 0.3 if should_have_pic else 1.0  # 应引用未引用扣分，不需要引用则满分

        if not available_images:
            # 有引用但没有可用图片信息，给个中性分
            return 0.5

        # 计算引用图片与问题的相关性
        scores = []
        for ref in pic_refs:
            pic_id = ref[0] or ref[1]
            # 找到对应图片
            matched = None
            for img in available_images:
                if img.get("id") == pic_id or pic_id in img.get("description", ""):
                    matched = img
                    break

            if matched:
                # 检查图片描述是否与问题相关
                desc = matched.get("description", "")
                keywords = matched.get("keywords", [])
                q_tokens = set(question)
                desc_tokens = set(desc)

                overlap = len(q_tokens & desc_tokens) / max(len(q_tokens), 1)
                keyword_hit = any(kw in question for kw in keywords)

                score = 0.5 * min(overlap * 2, 1.0) + 0.5 * (1.0 if keyword_hit else 0.0)
                scores.append(score)
            else:
                # 引用了不存在的图片
                scores.append(0.0)

        return sum(scores) / len(scores) if scores else 0.5


class ReadabilityScorer:
    """
    可读性评分器

    评估回答的格式质量：是否结构化、是否有步骤编号、长度是否合理
    """

    def score(self, answer: str) -> float:
        """
        评估可读性

        Args:
            answer: 模型回答

        Returns:
            0-1 之间的可读性分数
        """
        if not answer:
            return 0.0

        scores = []

        # 1. 是否有结构化标记（分点/步骤）
        has_structure = bool(re.search(
            r'(\d+[\.\、\)）]|[①②③④⑤]|[\*\-]\s|#{1,3}\s|步骤|Step)',
            answer
        ))
        scores.append(1.0 if has_structure else 0.3)

        # 2. 段落/换行合理性
        lines = [l for l in answer.split('\n') if l.strip()]
        if len(lines) >= 3:
            scores.append(1.0)
        elif len(lines) >= 2:
            scores.append(0.7)
        else:
            scores.append(0.3)

        # 3. 长度合理性（太短或太长都扣分）
        length = len(answer)
        if 50 <= length <= 1500:
            scores.append(1.0)
        elif 20 <= length < 50 or 1500 < length <= 2000:
            scores.append(0.6)
        else:
            scores.append(0.2)

        # 4. 是否有关键结构词
        structure_words = ["注意", "步骤", "首先", "然后", "最后", "建议",
                           "note", "step", "first", "then", "finally"]
        has_keywords = any(w in answer.lower() for w in structure_words)
        scores.append(0.8 if has_keywords else 0.4)

        return sum(scores) / len(scores)


class CompositeReward:
    """
    综合 Reward 计算器

    融合多个维度的评分，输出最终 reward

    面试讲法：
    "我们设计了六维度 reward 函数：
     r = 0.25*correctness + 0.2*grounding + 0.15*tool_sel + 0.2*rule_acc + 0.1*img_rel + 0.1*readability
     其中 grounding 使用 ROUGE-L + 关键词 overlap 计算，
     规则准确率通过关键词提取+极性判断评估，
     图片相关性通过引用标记检测评估。"
    """

    def __init__(
        self,
        correctness_weight: float = 0.25,
        grounding_weight: float = 0.20,
        tool_selection_weight: float = 0.15,
        rule_accuracy_weight: float = 0.20,
        image_relevance_weight: float = 0.10,
        readability_weight: float = 0.10,
    ):
        self.weights = {
            "correctness": correctness_weight,
            "grounding": grounding_weight,
            "tool_selection": tool_selection_weight,
            "rule_accuracy": rule_accuracy_weight,
            "image_relevance": image_relevance_weight,
            "readability": readability_weight,
        }
        self.grounding_scorer = GroundingScorer()
        self.tool_scorer = ToolSelectionScorer()
        self.rule_scorer = RuleAccuracyScorer()
        self.image_scorer = ImageRelevanceScorer()
        self.readability_scorer = ReadabilityScorer()

    def compute(
        self,
        answer: str,
        context: str,
        question: str,
        predicted_tool: str = "product_qa",
        correctness: Optional[float] = None,
        expected_keywords: List[str] = None,
        expected_polarity: str = None,
        available_images: List[Dict] = None,
    ) -> RewardScore:
        """
        计算综合 reward

        Args:
            answer: 模型回答
            context: 参考资料
            question: 用户问题
            predicted_tool: 预测使用的工具 (knowledge_graph/product_qa/general_cs)
            correctness: 正确性分数（由 LLM Judge 提供，可选）
            expected_keywords: 售后规则期望关键词（可选）
            expected_polarity: 售后规则期望极性 positive/negative（可选）
            available_images: 可用图片列表（可选）

        Returns:
            RewardScore 包含各维度分数和综合分
        """
        # 各维度评分
        grounding = self.grounding_scorer.score(answer, context)
        tool_sel = self.tool_scorer.score(question, predicted_tool)
        rule_acc = self.rule_scorer.score(answer, expected_keywords, expected_polarity)
        img_rel = self.image_scorer.score(answer, question, available_images)
        readability = self.readability_scorer.score(answer)

        # 正确性：如果没有 LLM Judge 分数，用其他维度近似
        if correctness is None:
            # 根据工具类型加权不同维度
            if predicted_tool == "knowledge_graph":
                correctness = rule_acc * 0.7 + readability * 0.3
            else:
                correctness = grounding * 0.7 + readability * 0.3

        # 动态调整权重：根据工具类型突出相关维度
        if predicted_tool == "knowledge_graph":
            # 知识图谱场景：突出规则准确率
            rule_weight = self.weights["rule_accuracy"] + 0.1
            grounding_weight = self.weights["grounding"] - 0.1
        else:
            rule_weight = self.weights["rule_accuracy"]
            grounding_weight = self.weights["grounding"]

        # 加权综合
        composite = (
            self.weights["correctness"] * correctness
            + grounding_weight * grounding
            + self.weights["tool_selection"] * tool_sel
            + rule_weight * rule_acc
            + self.weights["image_relevance"] * img_rel
            + self.weights["readability"] * readability
        )

        details = (
            f"correctness={correctness:.3f}, grounding={grounding:.3f}, "
            f"tool_sel={tool_sel:.1f}, rule_acc={rule_acc:.3f}, "
            f"img_rel={img_rel:.3f}, readability={readability:.3f}"
        )

        return RewardScore(
            correctness=correctness,
            grounding=grounding,
            tool_selection=tool_sel,
            rule_accuracy=rule_acc,
            image_relevance=img_rel,
            readability=readability,
            composite=composite,
            details=details,
        )
