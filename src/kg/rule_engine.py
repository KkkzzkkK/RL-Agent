"""
规则推理引擎
基于知识图谱进行售后规则推理，返回可解释的决策结果

核心功能：
1. 规则匹配：根据用户问题上下文匹配适用规则
2. 冲突消解：多规则命中时按优先级选择
3. 结果生成：生成结构化的推理结果
4. 自然语言理解：从问题中提取实体和意图

面试要点：
- 知识图谱 vs RAG：图谱适合强规则、强约束的场景，RAG 适合非结构化知识
- 可解释性：每个决策都有规则依据，避免大模型幻觉
- 规则优先级：确保特殊规则优先于通用规则
"""

import re
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
from loguru import logger

from src.kg.schema import (
    Rule,
    RuleResult,
    RuleCondition,
    ProductCategory,
    OrderStatus,
    AfterSaleType,
    IssueType,
    DEFAULT_RULES,
)


# ==================== 实体提取模式 ====================

# 商品类目关键词映射
CATEGORY_KEYWORDS = {
    "内衣": ["内衣", "内裤", "胸罩", "文胸", "睡衣", "泳衣", "泳装", "贴身"],
    "家电": ["冰箱", "空调", "洗衣机", "电视", "洗碗机", "烤箱", "微波炉", "热水器", "家电"],
    "食品": ["食品", "零食", "水果", "生鲜", "牛奶", "饮料", "蛋糕", "面包", "酸奶"],
    "3C数码": ["手机", "电脑", "平板", "耳机", "相机", "键盘", "鼠标", "显示器", "数码"],
    "服装": ["衣服", "裤子", "裙子", "外套", "T恤", "毛衣", "服装", "鞋", "帽子"],
    "虚拟商品": ["会员", "充值卡", "礼品卡", "电子券", "虚拟", "点卡"],
    "定制商品": ["定制", "定做", "个性化", "刻字", "印花"],
    "化妆品": ["化妆品", "护肤品", "面膜", "口红", "粉底", "眼影", "美妆"],
    "户外运动": ["健身", "运动", "跑步机", "单车", "哑铃", "瑜伽", "户外"],
}

# 问题类型关键词映射
ISSUE_KEYWORDS = {
    "质量问题": ["质量问题", "坏了", "故障", "损坏", "不工作", "有问题", "破损"],
    "无理由": ["无理由", "不想要", "不喜欢", "买错了", "不合适", "退货", "换货"],
    "发错货": ["发错", "错货", "不对", "不是我要的"],
    "少件/漏发": ["少件", "漏发", "缺少", "缺件", "没有收到全部"],
    "与描述不符": ["不符", "不一样", "色差", "尺码不对", "大小不对", "假货"],
    "过期/临期": ["过期", "临期", "变质", "发霉", "保质期"],
    "人为损坏": ["摔坏", "自己弄坏", "人为", "不小心"],
}

# 售后类型关键词映射
AFTERSALE_KEYWORDS = {
    "退货退款": ["退货", "退款", "全额退"],
    "换货": ["换货", "换一个", "更换"],
    "维修": ["维修", "修理", "修一下", "保修"],
    "投诉": ["投诉", "差评", "举报"],
    "补发": ["补发", "再发", "漏发补"],
}

# 时间相关模式
TIME_PATTERNS = [
    (r"(\d+)\s*天", lambda m: int(m.group(1))),
    (r"超过?\s*(\d+)\s*天", lambda m: int(m.group(1))),
    (r"(\d+)\s*周", lambda m: int(m.group(1)) * 7),
    (r"(\d+)\s*个?月", lambda m: int(m.group(1)) * 30),
    (r"一周", lambda m: 7),
    (r"半个?月", lambda m: 15),
    (r"一个?月", lambda m: 30),
]


@dataclass
class QueryContext:
    """查询上下文，从用户问题中提取的结构化信息"""
    category: Optional[str] = None          # 商品类目
    status: Optional[str] = None            # 订单状态
    issue_type: Optional[str] = None        # 问题类型
    aftersale_type: Optional[str] = None    # 售后类型
    days_since_signed: Optional[int] = None # 签收天数
    in_warranty: Optional[bool] = None      # 是否保修期内
    human_damage: Optional[bool] = None     # 是否人为损坏
    used: Optional[bool] = None             # 是否已使用
    raw_question: str = ""                  # 原始问题
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为规则评估所需的字典"""
        result = {}
        if self.category:
            result["category"] = self.category
        if self.status:
            result["status"] = self.status
        if self.issue_type:
            result["issue_type"] = self.issue_type
        if self.aftersale_type:
            result["aftersale_type"] = self.aftersale_type
        if self.days_since_signed is not None:
            result["days_since_signed"] = self.days_since_signed
        if self.in_warranty is not None:
            result["in_warranty"] = self.in_warranty
        if self.human_damage is not None:
            result["human_damage"] = self.human_damage
        if self.used is not None:
            result["used"] = self.used
        return result


class EntityExtractor:
    """
    实体提取器
    从用户问题中提取商品类目、问题类型、时间等关键实体
    """
    
    def extract(self, question: str) -> QueryContext:
        """
        从问题中提取上下文信息
        
        Args:
            question: 用户问题文本
            
        Returns:
            QueryContext 结构化上下文
        """
        context = QueryContext(raw_question=question)
        question_lower = question.lower()
        
        # 提取商品类目
        context.category = self._extract_category(question)
        
        # 提取问题类型
        context.issue_type = self._extract_issue_type(question)
        
        # 提取售后类型
        context.aftersale_type = self._extract_aftersale_type(question)
        
        # 提取时间信息
        context.days_since_signed = self._extract_days(question)
        
        # 提取其他特征
        context.human_damage = self._check_human_damage(question)
        context.in_warranty = self._check_warranty(question)
        context.used = self._check_used(question)
        
        # 推断订单状态
        context.status = self._infer_status(question, context)
        
        logger.debug(f"实体提取: {question[:50]}... -> {context.to_dict()}")
        return context
    
    def _extract_category(self, text: str) -> Optional[str]:
        """提取商品类目"""
        for category, keywords in CATEGORY_KEYWORDS.items():
            for kw in keywords:
                if kw in text:
                    return category
        return None
    
    def _extract_issue_type(self, text: str) -> Optional[str]:
        """提取问题类型"""
        for issue, keywords in ISSUE_KEYWORDS.items():
            for kw in keywords:
                if kw in text:
                    return issue
        
        # 默认推断：如果提到退换货但没有具体问题，认为是无理由
        if any(kw in text for kw in ["退货", "换货", "退款", "能退", "能换"]):
            return "无理由"
        return None
    
    def _extract_aftersale_type(self, text: str) -> Optional[str]:
        """提取售后类型"""
        for aftersale, keywords in AFTERSALE_KEYWORDS.items():
            for kw in keywords:
                if kw in text:
                    return aftersale
        return None
    
    def _extract_days(self, text: str) -> Optional[int]:
        """提取天数"""
        for pattern, extractor in TIME_PATTERNS:
            match = re.search(pattern, text)
            if match:
                return extractor(match)
        
        # 关键词推断
        if "超过7天" in text or "超7天" in text:
            return 8
        if "7天内" in text or "七天内" in text:
            return 3
        return None
    
    def _check_human_damage(self, text: str) -> Optional[bool]:
        """检查是否人为损坏"""
        if any(kw in text for kw in ["人为", "自己弄坏", "摔坏", "不小心"]):
            return True
        if any(kw in text for kw in ["质量问题", "本身有问题", "出厂问题"]):
            return False
        return None
    
    def _check_warranty(self, text: str) -> Optional[bool]:
        """检查是否保修期内"""
        if any(kw in text for kw in ["保修期内", "在保修", "还在保"]):
            return True
        if any(kw in text for kw in ["过保", "保修期外", "过了保修"]):
            return False
        return None
    
    def _check_used(self, text: str) -> Optional[bool]:
        """检查是否已使用"""
        if any(kw in text for kw in ["用过", "使用过", "穿过", "试过", "激活"]):
            return True
        if any(kw in text for kw in ["没用", "未使用", "未拆封", "没打开"]):
            return False
        return None
    
    def _infer_status(self, text: str, context: QueryContext) -> Optional[str]:
        """推断订单状态"""
        if "未发货" in text or "还没发" in text:
            return "未发货"
        if "已发货" in text or "在路上" in text:
            return "已发货"
        if context.days_since_signed:
            if context.days_since_signed > 7:
                return "签收超7天"
            return "签收7天内"
        if "收到" in text or "签收" in text:
            return "已签收"
        return None


class RuleEngine:
    """
    规则推理引擎
    
    基于预定义规则和知识图谱进行售后决策推理
    """
    
    def __init__(self, rules: List[Rule] = None):
        """
        初始化规则引擎
        
        Args:
            rules: 规则列表，默认使用预定义规则
        """
        self.rules = rules or DEFAULT_RULES.copy()
        self.extractor = EntityExtractor()
        
        # 按优先级排序
        self.rules.sort(key=lambda r: r.priority, reverse=True)
        logger.info(f"规则引擎初始化完成，加载 {len(self.rules)} 条规则")
    
    def add_rule(self, rule: Rule):
        """添加规则"""
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority, reverse=True)
    
    def query(
        self,
        question: str,
        context: Dict[str, Any] = None,
    ) -> RuleResult:
        """
        查询规则推理结果
        
        Args:
            question: 用户问题
            context: 额外上下文（如订单信息）
            
        Returns:
            RuleResult 推理结果
        """
        # 1. 从问题中提取实体
        extracted = self.extractor.extract(question)
        
        # 2. 合并额外上下文
        query_context = extracted.to_dict()
        if context:
            query_context.update(context)
        
        logger.info(f"规则查询上下文: {query_context}")
        
        # 3. 匹配规则
        matched_rules = []
        for rule in self.rules:
            if rule.matches(query_context):
                matched_rules.append(rule)
                logger.debug(f"命中规则: {rule.name} (优先级 {rule.priority})")
        
        # 4. 选择最高优先级规则
        if matched_rules:
            best_rule = matched_rules[0]  # 已按优先级排序
            related = [r.name for r in matched_rules[1:4]]
            
            return RuleResult(
                allowed=(best_rule.result == "允许"),
                rule_id=best_rule.id,
                rule_name=best_rule.name,
                reason=best_rule.reason,
                action=best_rule.action,
                confidence=1.0,
                related_rules=related,
            )
        
        # 5. 无匹配规则，返回默认结果
        return self._default_result(question, query_context)
    
    def _default_result(
        self,
        question: str,
        context: Dict[str, Any],
    ) -> RuleResult:
        """生成默认结果（无规则命中时）"""
        return RuleResult(
            allowed=True,
            rule_id="default",
            rule_name="通用售后政策",
            reason="根据平台通用售后政策，建议您联系人工客服获取更详细的帮助。",
            action="请在App内进入「我的订单」-「申请售后」，或拨打客服热线 400-xxx-xxxx。",
            confidence=0.5,
            related_rules=[],
        )
    
    def explain(self, rule_id: str) -> Optional[str]:
        """解释某条规则"""
        for rule in self.rules:
            if rule.id == rule_id:
                return (
                    f"**规则名称**：{rule.name}\n\n"
                    f"**规则说明**：{rule.description}\n\n"
                    f"**判断结果**：{rule.result}\n\n"
                    f"**依据**：{rule.reason}\n\n"
                    f"**操作建议**：{rule.action}"
                )
        return None
    
    def list_rules(self) -> List[Dict[str, str]]:
        """列出所有规则"""
        return [
            {
                "id": r.id,
                "name": r.name,
                "description": r.description,
                "priority": r.priority,
            }
            for r in self.rules
        ]


# 单例模式
_rule_engine_instance: Optional[RuleEngine] = None


def get_rule_engine() -> RuleEngine:
    """获取规则引擎单例"""
    global _rule_engine_instance
    if _rule_engine_instance is None:
        _rule_engine_instance = RuleEngine()
    return _rule_engine_instance
