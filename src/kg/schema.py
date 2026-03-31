"""
知识图谱 Schema 定义
定义售后规则涉及的实体、关系和规则结构

实体类型：
- 商品类目 (ProductCategory): 家电、服装、食品、3C数码等
- 订单状态 (OrderStatus): 未发货、已发货、已签收、超时等
- 售后类型 (AfterSaleType): 退货、换货、维修、投诉等
- 规则条件 (RuleCondition): 时间限制、质量问题、人为损坏等

关系类型：
- 属于 (BELONGS_TO): 商品属于某类目
- 支持 (SUPPORTS): 类目支持某种售后类型
- 不支持 (NOT_SUPPORTS): 类目不支持某种售后类型
- 依赖 (DEPENDS_ON): 售后类型依赖某些条件
- 触发 (TRIGGERS): 条件触发某些规则
"""

from enum import Enum
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field


# ==================== 枚举定义 ====================

class ProductCategory(Enum):
    """商品类目"""
    APPLIANCE = "家电"           # 冰箱、空调、洗衣机等
    CLOTHING = "服装"            # 衣服、鞋帽等
    UNDERWEAR = "内衣"           # 贴身衣物
    FOOD = "食品"                # 生鲜、零食等
    DIGITAL = "3C数码"           # 手机、电脑等
    FURNITURE = "家具"           # 桌椅、床等
    COSMETICS = "化妆品"         # 护肤品、彩妆等
    OUTDOOR = "户外运动"         # 健身器材、运动装备等
    BABY = "母婴用品"            # 奶粉、纸尿裤等
    BOOK = "图书"                # 书籍、杂志等
    VIRTUAL = "虚拟商品"         # 会员卡、充值卡等
    CUSTOM = "定制商品"          # 定制服装、定制家具等
    OTHER = "其他"


class OrderStatus(Enum):
    """订单状态"""
    UNPAID = "待付款"
    PAID = "已付款"
    UNSHIPPED = "未发货"
    SHIPPED = "已发货"
    SIGNED = "已签收"
    WITHIN_7_DAYS = "签收7天内"
    OVER_7_DAYS = "签收超7天"
    WITHIN_15_DAYS = "签收15天内"
    OVER_15_DAYS = "签收超15天"
    WITHIN_WARRANTY = "保修期内"
    OUT_OF_WARRANTY = "保修期外"


class AfterSaleType(Enum):
    """售后类型"""
    RETURN_REFUND = "退货退款"
    EXCHANGE = "换货"
    REFUND_ONLY = "仅退款"
    REPAIR = "维修"
    COMPLAINT = "投诉"
    PRICE_PROTECTION = "保价"
    MISSING_ITEM = "补发"
    INVOICE = "开发票"


class IssueType(Enum):
    """问题类型"""
    QUALITY_ISSUE = "质量问题"
    WRONG_ITEM = "发错货"
    MISSING_ITEM = "少件/漏发"
    DAMAGED = "破损"
    NOT_AS_DESCRIBED = "与描述不符"
    NO_REASON = "无理由"
    HUMAN_DAMAGE = "人为损坏"
    SIZE_ISSUE = "尺码问题"
    CHANGE_MIND = "不想要了"
    COUNTERFEIT = "假货"
    EXPIRED = "过期/临期"


class RelationType(Enum):
    """关系类型"""
    BELONGS_TO = "属于"
    SUPPORTS = "支持"
    NOT_SUPPORTS = "不支持"
    DEPENDS_ON = "依赖"
    TRIGGERS = "触发"
    REQUIRES = "需要"
    EXCLUDES = "排除"


# ==================== 实体定义 ====================

@dataclass
class Entity:
    """图谱实体基类"""
    id: str
    name: str
    entity_type: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    """图谱关系"""
    source_id: str
    target_id: str
    relation_type: RelationType
    properties: Dict[str, Any] = field(default_factory=dict)


# ==================== 规则定义 ====================

@dataclass
class RuleCondition:
    """规则条件"""
    field: str              # 条件字段：category, status, issue_type, days
    operator: str           # 操作符：eq, ne, in, not_in, lt, gt, le, ge
    value: Any              # 条件值
    
    def evaluate(self, context: Dict[str, Any]) -> bool:
        """评估条件是否满足"""
        actual_value = context.get(self.field)
        if actual_value is None:
            return False
            
        if self.operator == "eq":
            return actual_value == self.value
        elif self.operator == "ne":
            return actual_value != self.value
        elif self.operator == "in":
            return actual_value in self.value
        elif self.operator == "not_in":
            return actual_value not in self.value
        elif self.operator == "lt":
            return actual_value < self.value
        elif self.operator == "gt":
            return actual_value > self.value
        elif self.operator == "le":
            return actual_value <= self.value
        elif self.operator == "ge":
            return actual_value >= self.value
        elif self.operator == "contains":
            return self.value in str(actual_value)
        return False


@dataclass
class Rule:
    """售后规则"""
    id: str
    name: str
    description: str
    conditions: List[RuleCondition]     # 规则条件（AND 关系）
    result: str                         # 允许/不允许
    reason: str                         # 规则依据
    action: str                         # 建议操作
    priority: int = 0                   # 优先级，数值越高越优先
    
    def matches(self, context: Dict[str, Any]) -> bool:
        """检查规则是否匹配上下文"""
        return all(cond.evaluate(context) for cond in self.conditions)


@dataclass
class RuleResult:
    """规则推理结果"""
    allowed: bool                       # 是否允许
    rule_id: str                        # 命中的规则 ID
    rule_name: str                      # 命中的规则名称
    reason: str                         # 判断依据
    action: str                         # 建议操作/流程
    confidence: float = 1.0             # 置信度
    related_rules: List[str] = field(default_factory=list)  # 相关规则
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "allowed": self.allowed,
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "reason": self.reason,
            "action": self.action,
            "confidence": self.confidence,
            "related_rules": self.related_rules,
        }
    
    def to_answer(self) -> str:
        """生成自然语言回答"""
        if self.allowed:
            answer = f"根据售后政策，您的请求**可以**办理。\n\n"
        else:
            answer = f"根据售后政策，您的请求**暂不支持**办理。\n\n"
        
        answer += f"**判断依据**：{self.reason}\n\n"
        answer += f"**操作建议**：{self.action}"
        
        return answer


# ==================== 预定义规则模板 ====================

# 贴身用品不支持无理由退换
INTIMATE_NO_RETURN_RULE = Rule(
    id="intimate_no_return",
    name="贴身用品无理由退换限制",
    description="内衣、泳装等贴身用品，非质量问题不支持无理由退换货",
    conditions=[
        RuleCondition("category", "in", ["内衣", "泳装", "贴身衣物"]),
        RuleCondition("issue_type", "eq", "无理由"),
    ],
    result="不允许",
    reason="根据《消费者权益保护法》第二十五条，消费者定作的，鲜活易腐的，"
           "在线下载或者消费者拆封的音像制品、计算机软件等数字化商品，"
           "交付的报纸、期刊，以及根据商品性质并经消费者在购买时确认不宜退货的商品，"
           "不适用无理由退货。贴身衣物出于卫生考虑，属于不宜退货商品。",
    action="如商品存在质量问题，可申请质量问题退换货，需提供商品问题照片作为凭证。",
    priority=10,
)

# 超过7天不支持无理由退换
OVER_7_DAYS_NO_RETURN_RULE = Rule(
    id="over_7_days_no_return",
    name="超7天无理由退换限制",
    description="签收超过7天，不支持无理由退换货",
    conditions=[
        RuleCondition("days_since_signed", "gt", 7),
        RuleCondition("issue_type", "eq", "无理由"),
    ],
    result="不允许",
    reason="根据平台退换货政策，无理由退换货需在签收后7天内申请。您的订单已超过7天。",
    action="如商品存在质量问题，仍可申请质量问题售后，需在签收后15天内提交。",
    priority=8,
)

# 质量问题支持退换
QUALITY_ISSUE_RETURN_RULE = Rule(
    id="quality_issue_return",
    name="质量问题退换支持",
    description="商品存在质量问题，支持退换货",
    conditions=[
        RuleCondition("issue_type", "eq", "质量问题"),
        RuleCondition("days_since_signed", "le", 15),
    ],
    result="允许",
    reason="商品存在质量问题，根据《产品质量法》和平台售后政策，您有权申请退换货。",
    action="请拍摄商品问题照片，在售后页面提交申请，客服将在24小时内审核处理。运费由商家承担。",
    priority=9,
)

# 食品过期支持退款
FOOD_EXPIRED_RULE = Rule(
    id="food_expired",
    name="食品过期/临期退款",
    description="收到过期或临期食品，支持退款",
    conditions=[
        RuleCondition("category", "eq", "食品"),
        RuleCondition("issue_type", "in", ["过期/临期", "质量问题"]),
    ],
    result="允许",
    reason="食品安全关系消费者健康，收到过期或临期食品可申请全额退款。",
    action="请拍摄商品生产日期/保质期照片，提交退款申请。此类问题平台将优先处理。",
    priority=10,
)

# 虚拟商品不支持退款
VIRTUAL_NO_REFUND_RULE = Rule(
    id="virtual_no_refund",
    name="虚拟商品退款限制",
    description="虚拟商品一经使用不支持退款",
    conditions=[
        RuleCondition("category", "eq", "虚拟商品"),
        RuleCondition("used", "eq", True),
    ],
    result="不允许",
    reason="虚拟商品（如充值卡、会员服务）一经使用或激活，无法退款。",
    action="如商品未使用且存在问题，请联系客服核实处理。",
    priority=10,
)

# 定制商品不支持退换
CUSTOM_NO_RETURN_RULE = Rule(
    id="custom_no_return",
    name="定制商品退换限制",
    description="定制商品不支持无理由退换",
    conditions=[
        RuleCondition("category", "eq", "定制商品"),
        RuleCondition("issue_type", "eq", "无理由"),
    ],
    result="不允许",
    reason="定制商品根据消费者要求专门制作，非质量问题不支持退换货。",
    action="如商品与定制要求不符或存在质量问题，可申请售后处理。",
    priority=10,
)

# 未发货支持取消
UNSHIPPED_CANCEL_RULE = Rule(
    id="unshipped_cancel",
    name="未发货取消订单",
    description="未发货订单可随时取消",
    conditions=[
        RuleCondition("status", "eq", "未发货"),
    ],
    result="允许",
    reason="订单尚未发货，您可以随时取消订单并申请退款。",
    action="请在订单详情页点击「取消订单」，退款将在1-3个工作日内原路返回。",
    priority=10,
)

# 家电保修期内免费维修
APPLIANCE_WARRANTY_RULE = Rule(
    id="appliance_warranty",
    name="家电保修期内维修",
    description="家电类商品保修期内免费维修",
    conditions=[
        RuleCondition("category", "eq", "家电"),
        RuleCondition("issue_type", "eq", "维修"),
        RuleCondition("in_warranty", "eq", True),
        RuleCondition("human_damage", "eq", False),
    ],
    result="允许",
    reason="您的商品在保修期内，非人为损坏可享受免费维修服务。",
    action="请联系官方售后预约上门维修，或将商品寄至指定维修点。维修周期约7-15个工作日。",
    priority=8,
)

# 人为损坏收费维修
HUMAN_DAMAGE_REPAIR_RULE = Rule(
    id="human_damage_repair",
    name="人为损坏收费维修",
    description="人为损坏需收费维修",
    conditions=[
        RuleCondition("issue_type", "eq", "维修"),
        RuleCondition("human_damage", "eq", True),
    ],
    result="允许",
    reason="商品为人为损坏，不在免费保修范围内，需支付维修费用。",
    action="请联系官方售后获取维修报价，确认后安排维修。",
    priority=7,
)

# 默认7天无理由退换
DEFAULT_7_DAY_RETURN_RULE = Rule(
    id="default_7_day_return",
    name="7天无理由退换货",
    description="普通商品7天内支持无理由退换",
    conditions=[
        RuleCondition("days_since_signed", "le", 7),
        RuleCondition("category", "not_in", ["内衣", "食品", "虚拟商品", "定制商品"]),
    ],
    result="允许",
    reason="根据平台7天无理由退换货政策，您的商品在退换货期限内。",
    action="请确保商品完好、配件齐全、不影响二次销售，在售后页面提交申请。退货运费由买家承担。",
    priority=5,
)


# 导出所有预定义规则
DEFAULT_RULES = [
    INTIMATE_NO_RETURN_RULE,
    OVER_7_DAYS_NO_RETURN_RULE,
    QUALITY_ISSUE_RETURN_RULE,
    FOOD_EXPIRED_RULE,
    VIRTUAL_NO_REFUND_RULE,
    CUSTOM_NO_RETURN_RULE,
    UNSHIPPED_CANCEL_RULE,
    APPLIANCE_WARRANTY_RULE,
    HUMAN_DAMAGE_REPAIR_RULE,
    DEFAULT_7_DAY_RETURN_RULE,
]
