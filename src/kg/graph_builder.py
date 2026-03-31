"""
知识图谱构建器
基于 NetworkX 构建售后规则知识图谱，支持图结构存储和查询

功能：
1. 从 JSON 规则文件加载三元组
2. 构建实体-关系图
3. 支持图遍历和路径查询
4. 导出为多种格式（JSON、GraphML）

面试要点：
- 使用 NetworkX 轻量级图存储，适合中小规模规则
- 大规模场景可扩展到 Neo4j
- 支持规则热更新，无需重启服务
"""

import json
from pathlib import Path
from typing import List, Dict, Optional, Any, Set, Tuple
from dataclasses import dataclass, asdict
from loguru import logger

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    logger.warning("NetworkX 未安装，部分图谱功能不可用")

from src.kg.schema import (
    Entity,
    Relation,
    Rule,
    RuleCondition,
    RelationType,
    ProductCategory,
    DEFAULT_RULES,
)


@dataclass
class Triple:
    """三元组（主语-谓语-宾语）"""
    subject: str
    predicate: str
    object: str
    properties: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.properties is None:
            self.properties = {}


class KnowledgeGraph:
    """
    知识图谱
    
    使用 NetworkX 构建有向图，存储实体和关系
    """
    
    def __init__(self):
        """初始化知识图谱"""
        if not HAS_NETWORKX:
            raise ImportError("请安装 networkx: pip install networkx")
        
        self.graph = nx.DiGraph()
        self.entities: Dict[str, Entity] = {}
        self.rules: List[Rule] = []
        
    def add_entity(self, entity: Entity):
        """添加实体节点"""
        self.entities[entity.id] = entity
        self.graph.add_node(
            entity.id,
            name=entity.name,
            entity_type=entity.entity_type,
            **entity.properties,
        )
        
    def add_relation(self, relation: Relation):
        """添加关系边"""
        self.graph.add_edge(
            relation.source_id,
            relation.target_id,
            relation_type=relation.relation_type.value,
            **relation.properties,
        )
        
    def add_triple(self, triple: Triple):
        """添加三元组"""
        # 确保节点存在
        if triple.subject not in self.graph:
            self.graph.add_node(triple.subject, name=triple.subject)
        if triple.object not in self.graph:
            self.graph.add_node(triple.object, name=triple.object)
        
        # 添加边
        self.graph.add_edge(
            triple.subject,
            triple.object,
            predicate=triple.predicate,
            **triple.properties,
        )
        
    def add_rule(self, rule: Rule):
        """添加规则"""
        self.rules.append(rule)
        
    def query_neighbors(
        self,
        entity_id: str,
        relation_type: Optional[str] = None,
    ) -> List[Tuple[str, str, Dict]]:
        """
        查询实体的邻居
        
        Args:
            entity_id: 实体 ID
            relation_type: 可选，筛选特定关系类型
            
        Returns:
            [(邻居ID, 关系类型, 边属性), ...]
        """
        results = []
        if entity_id not in self.graph:
            return results
            
        for _, neighbor, data in self.graph.edges(entity_id, data=True):
            rel_type = data.get("relation_type") or data.get("predicate", "")
            if relation_type is None or rel_type == relation_type:
                results.append((neighbor, rel_type, data))
                
        return results
    
    def query_path(
        self,
        source: str,
        target: str,
    ) -> Optional[List[str]]:
        """查询两个实体间的路径"""
        try:
            return nx.shortest_path(self.graph, source, target)
        except nx.NetworkXNoPath:
            return None
        except nx.NodeNotFound:
            return None
    
    def query_subgraph(
        self,
        entity_id: str,
        depth: int = 2,
    ) -> "KnowledgeGraph":
        """获取以某实体为中心的子图"""
        if entity_id not in self.graph:
            return KnowledgeGraph()
        
        # BFS 获取 depth 跳内的节点
        nodes = {entity_id}
        frontier = {entity_id}
        
        for _ in range(depth):
            new_frontier = set()
            for node in frontier:
                new_frontier.update(self.graph.successors(node))
                new_frontier.update(self.graph.predecessors(node))
            new_frontier -= nodes
            nodes.update(new_frontier)
            frontier = new_frontier
        
        subgraph = KnowledgeGraph()
        subgraph.graph = self.graph.subgraph(nodes).copy()
        return subgraph
    
    def get_entity(self, entity_id: str) -> Optional[Entity]:
        """获取实体"""
        return self.entities.get(entity_id)
    
    def get_stats(self) -> Dict[str, int]:
        """获取图谱统计信息"""
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "entities": len(self.entities),
            "rules": len(self.rules),
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """导出为字典"""
        return {
            "nodes": [
                {"id": n, **self.graph.nodes[n]}
                for n in self.graph.nodes
            ],
            "edges": [
                {"source": u, "target": v, **d}
                for u, v, d in self.graph.edges(data=True)
            ],
            "rules": [
                {
                    "id": r.id,
                    "name": r.name,
                    "description": r.description,
                    "result": r.result,
                    "reason": r.reason,
                    "action": r.action,
                }
                for r in self.rules
            ],
        }
    
    def save(self, path: Path):
        """保存图谱到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        data = self.to_dict()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"知识图谱已保存: {path}")
    
    def load(self, path: Path):
        """从文件加载图谱"""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"图谱文件不存在: {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 加载节点
        for node in data.get("nodes", []):
            node_id = node.pop("id")
            self.graph.add_node(node_id, **node)
        
        # 加载边
        for edge in data.get("edges", []):
            source = edge.pop("source")
            target = edge.pop("target")
            self.graph.add_edge(source, target, **edge)
        
        logger.info(f"知识图谱加载完成: {self.get_stats()}")


class GraphBuilder:
    """
    图谱构建器
    从各种数据源构建知识图谱
    """
    
    def __init__(self):
        self.graph = KnowledgeGraph()
        
    def build_from_rules(self, rules: List[Rule] = None) -> KnowledgeGraph:
        """
        从规则列表构建图谱
        
        将规则转换为图谱结构：
        - 规则节点
        - 条件节点
        - 规则与条件的关系
        """
        rules = rules or DEFAULT_RULES
        
        for rule in rules:
            # 添加规则节点
            rule_entity = Entity(
                id=f"rule:{rule.id}",
                name=rule.name,
                entity_type="rule",
                properties={
                    "description": rule.description,
                    "result": rule.result,
                    "priority": rule.priority,
                },
            )
            self.graph.add_entity(rule_entity)
            self.graph.add_rule(rule)
            
            # 添加条件节点和关系
            for i, cond in enumerate(rule.conditions):
                cond_id = f"cond:{rule.id}:{i}"
                cond_entity = Entity(
                    id=cond_id,
                    name=f"{cond.field} {cond.operator} {cond.value}",
                    entity_type="condition",
                    properties={
                        "field": cond.field,
                        "operator": cond.operator,
                        "value": str(cond.value),
                    },
                )
                self.graph.add_entity(cond_entity)
                
                # 规则依赖条件
                self.graph.add_relation(Relation(
                    source_id=f"rule:{rule.id}",
                    target_id=cond_id,
                    relation_type=RelationType.DEPENDS_ON,
                ))
        
        logger.info(f"从规则构建图谱完成: {self.graph.get_stats()}")
        return self.graph
    
    def build_from_json(self, json_path: Path) -> KnowledgeGraph:
        """
        从 JSON 文件构建图谱
        
        JSON 格式：
        {
            "triples": [
                {"subject": "...", "predicate": "...", "object": "..."},
                ...
            ],
            "rules": [...]
        }
        """
        json_path = Path(json_path)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 加载三元组
        for triple_data in data.get("triples", []):
            triple = Triple(
                subject=triple_data["subject"],
                predicate=triple_data["predicate"],
                object=triple_data["object"],
                properties=triple_data.get("properties", {}),
            )
            self.graph.add_triple(triple)
        
        # 加载规则
        for rule_data in data.get("rules", []):
            conditions = [
                RuleCondition(
                    field=c["field"],
                    operator=c["operator"],
                    value=c["value"],
                )
                for c in rule_data.get("conditions", [])
            ]
            rule = Rule(
                id=rule_data["id"],
                name=rule_data["name"],
                description=rule_data.get("description", ""),
                conditions=conditions,
                result=rule_data["result"],
                reason=rule_data.get("reason", ""),
                action=rule_data.get("action", ""),
                priority=rule_data.get("priority", 0),
            )
            self.graph.add_rule(rule)
        
        logger.info(f"从 JSON 构建图谱完成: {self.graph.get_stats()}")
        return self.graph
    
    def build_category_graph(self) -> KnowledgeGraph:
        """
        构建商品类目层级图谱
        """
        # 定义类目层级
        categories = {
            "商品": ["家电", "服装", "食品", "3C数码", "家具", "化妆品", "户外运动", "母婴用品"],
            "服装": ["内衣", "外套", "裤子", "裙子"],
            "家电": ["大家电", "小家电"],
            "大家电": ["冰箱", "空调", "洗衣机", "电视"],
            "小家电": ["吹风机", "烤箱", "微波炉", "电饭煲"],
            "3C数码": ["手机", "电脑", "平板", "相机", "耳机"],
        }
        
        # 定义类目属性
        category_properties = {
            "内衣": {"returnable": False, "reason": "贴身用品"},
            "食品": {"returnable": False, "reason": "生鲜易腐"},
            "虚拟商品": {"returnable": False, "reason": "一经使用无法退换"},
            "定制商品": {"returnable": False, "reason": "按需定制"},
        }
        
        for parent, children in categories.items():
            # 添加父节点
            if parent not in [n for n in self.graph.graph.nodes]:
                self.graph.add_entity(Entity(
                    id=f"cat:{parent}",
                    name=parent,
                    entity_type="category",
                    properties=category_properties.get(parent, {}),
                ))
            
            # 添加子节点和关系
            for child in children:
                self.graph.add_entity(Entity(
                    id=f"cat:{child}",
                    name=child,
                    entity_type="category",
                    properties=category_properties.get(child, {}),
                ))
                self.graph.add_relation(Relation(
                    source_id=f"cat:{child}",
                    target_id=f"cat:{parent}",
                    relation_type=RelationType.BELONGS_TO,
                ))
        
        return self.graph


def build_default_graph() -> KnowledgeGraph:
    """构建默认知识图谱"""
    builder = GraphBuilder()
    
    # 1. 构建规则图谱
    builder.build_from_rules()
    
    # 2. 构建类目层级
    builder.build_category_graph()
    
    return builder.graph


# 单例
_default_graph: Optional[KnowledgeGraph] = None


def get_knowledge_graph() -> KnowledgeGraph:
    """获取默认知识图谱"""
    global _default_graph
    if _default_graph is None:
        _default_graph = build_default_graph()
    return _default_graph
