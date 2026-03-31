"""
知识图谱模块
负责售后规则的结构化存储、推理和查询

核心组件：
- schema: 图谱实体和关系定义
- rule_engine: 规则推理引擎
- graph_builder: 图谱构建工具

业务场景：
电商售后规则（退换货、维修、投诉等）需要精确的逻辑判断，
知识图谱通过结构化存储规则关系，支持可解释的推理决策。
"""

from src.kg.schema import (
    Entity,
    Relation,
    Rule,
    RuleResult,
    ProductCategory,
    OrderStatus,
    AfterSaleType,
)
from src.kg.rule_engine import RuleEngine, get_rule_engine
from src.kg.graph_builder import KnowledgeGraph

__all__ = [
    "Entity",
    "Relation",
    "Rule",
    "RuleResult",
    "ProductCategory",
    "OrderStatus",
    "AfterSaleType",
    "RuleEngine",
    "get_rule_engine",
    "KnowledgeGraph",
]
