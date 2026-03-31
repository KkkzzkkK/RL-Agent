"""
LLM-as-Judge 自动评分器
对齐竞赛 1-5 分评分标准，用 LLM 自动为 RAG 回答打分

评分维度：
  1 分 — 质量差：回答未回应问题，结构混乱或缺失，图片无关或无帮助
  2 分 — 质量一般：部分回应问题但不完整，结构较弱，图文结合差
  3 分 — 质量中等：回应了问题但缺乏深度，结构清晰但可优化
  4 分 — 质量良好：回答清晰全面，结构合理，图片有助理解
  5 分 — 质量优秀：回答详细有深度，结构严谨，图文完美互补
"""
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
from loguru import logger


@dataclass
class JudgeResult:
    """评分结果"""
    question_id: int
    question: str
    answer: str
    images: List[str]
    score: int            # 1-5 分
    reasoning: str        # 评分理由
    category: str         # 题目类别


# 评分 Prompt（对齐竞赛评分标准）
JUDGE_SYSTEM_PROMPT = """你是一个专业的客服回答质量评审专家。请根据以下评分标准，对客服智能体的回答进行评分。

## 评分标准（1-5 分）

1 分（质量差）：回答未回应问题，结构混乱或缺失，图片无关或无帮助。
2 分（质量一般）：回答部分回应问题，但不完整；结构较弱，图文结合较差或仅部分有帮助。
3 分（质量中等）：回答回应了问题，但缺乏深度；结构清晰但可优化；图片有一定帮助，但未充分提升理解。
4 分（质量良好）：回答清晰、较为全面；结构逻辑清晰、组织合理，图片有助于理解文本。
5 分（质量优秀）：回答详细、有深度；结构严谨连贯，图片与文本完美互补，显著提升理解效果。

## 评分要点

- **内容完整性**：是否完整回答了用户的所有子问题
- **准确性**：信息是否正确，是否有编造内容
- **结构化**：是否使用了分点、分步骤等清晰格式
- **图片引用**：是否恰当引用了相关图片，图片是否有助于理解
- **语言质量**：是否专业、友好、易懂

## 输出格式

请严格按以下 JSON 格式输出，不要输出任何其他内容：
```json
{
  "score": <1-5的整数>,
  "reasoning": "<50字以内的评分理由>"
}
```"""

JUDGE_USER_TEMPLATE = """请评估以下客服回答的质量：

【用户问题】
{question}

【客服回答】
{answer}

【引用图片数量】
{image_count} 张

请按照评分标准给出 1-5 分的评分和简要理由，严格按 JSON 格式输出。"""


class LLMJudge:
    """
    LLM-as-Judge 评分器

    使用 LLM 模型作为裁判，自动评估 RAG 系统回答的质量。
    支持结果缓存，避免重复调用 API。
    """

    def __init__(self, cache_dir: Optional[Path] = None):
        """
        初始化评分器

        Args:
            cache_dir: 缓存目录，用于存储已评分的结果
        """
        self.cache_dir = cache_dir
        self._cache: Dict[str, JudgeResult] = {}

        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_cache()

    def _load_cache(self):
        """从磁盘加载缓存"""
        if not self.cache_dir:
            return
        cache_file = self.cache_dir / "judge_cache.json"
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for key, val in data.items():
                    self._cache[key] = JudgeResult(**val)
                logger.info(f"加载评分缓存: {len(self._cache)} 条")
            except Exception as e:
                logger.warning(f"加载缓存失败: {e}")

    def _save_cache(self):
        """将缓存保存到磁盘"""
        if not self.cache_dir:
            return
        cache_file = self.cache_dir / "judge_cache.json"
        data = {k: asdict(v) for k, v in self._cache.items()}
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _make_cache_key(self, question: str, answer: str) -> str:
        """生成缓存 key（基于问题+回答的哈希）"""
        content = f"{question}|||{answer}"
        return hashlib.md5(content.encode()).hexdigest()

    def judge_single(
        self,
        question_id: int,
        question: str,
        answer: str,
        images: List[str],
        category: str = "product_qa",
        use_cache: bool = True,
    ) -> JudgeResult:
        """
        对单个回答进行评分

        Args:
            question_id: 题目 ID
            question: 用户问题
            answer: 系统回答
            images: 引用的图片列表
            category: 题目类别
            use_cache: 是否使用缓存

        Returns:
            JudgeResult 评分结果
        """
        # 检查缓存
        cache_key = self._make_cache_key(question, answer)
        if use_cache and cache_key in self._cache:
            logger.debug(f"[ID {question_id}] 使用缓存评分")
            return self._cache[cache_key]

        # 调用 LLM 评分
        from src.llm.client import get_llm_client
        llm = get_llm_client()

        user_message = JUDGE_USER_TEMPLATE.format(
            question=question,
            answer=answer[:2000],  # 截断过长回答
            image_count=len(images),
        )

        try:
            response = llm.chat(
                user_message=user_message,
                system_prompt=JUDGE_SYSTEM_PROMPT,
                temperature=0.1,  # 低温度保证评分稳定性
                max_tokens=256,
            )

            # 解析 JSON 响应
            score, reasoning = self._parse_response(response)

        except Exception as e:
            logger.error(f"[ID {question_id}] LLM 评分失败: {e}")
            score = 0
            reasoning = f"评分失败: {str(e)}"

        result = JudgeResult(
            question_id=question_id,
            question=question,
            answer=answer[:500],  # 缓存中只保留前 500 字
            images=images,
            score=score,
            reasoning=reasoning,
            category=category,
        )

        # 存入缓存
        self._cache[cache_key] = result
        self._save_cache()

        return result

    def _parse_response(self, response: str) -> tuple:
        """
        解析 LLM 评分响应

        支持多种格式：标准 JSON、markdown 代码块包裹的 JSON
        """
        import re

        # 尝试提取 JSON 块
        # 先尝试 markdown 代码块
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1).strip()
        else:
            # 尝试直接找 JSON 对象
            json_match = re.search(r'\{[^{}]*"score"[^{}]*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                # 最后尝试直接解析整个响应
                json_str = response.strip()

        try:
            data = json.loads(json_str)
            score = int(data.get("score", 0))
            reasoning = str(data.get("reasoning", ""))

            # 分数范围校验
            if score < 1 or score > 5:
                logger.warning(f"评分超出范围: {score}，截断到 [1, 5]")
                score = max(1, min(5, score))

            return score, reasoning

        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"JSON 解析失败，尝试正则提取: {e}")
            # 正则提取分数
            score_match = re.search(r'["\']?score["\']?\s*[:：]\s*(\d)', response)
            if score_match:
                score = int(score_match.group(1))
                score = max(1, min(5, score))
                return score, "（JSON 解析失败，正则提取分数）"
            return 0, f"解析失败: {response[:100]}"

    def judge_batch(
        self,
        items: List[Dict],
        use_cache: bool = True,
    ) -> List[JudgeResult]:
        """
        批量评分

        Args:
            items: 评分项列表，每项包含:
                - question_id, question, answer, images, category
            use_cache: 是否使用缓存

        Returns:
            评分结果列表
        """
        results = []
        for i, item in enumerate(items):
            logger.info(f"评分进度: {i+1}/{len(items)} | ID={item['question_id']}")
            result = self.judge_single(
                question_id=item["question_id"],
                question=item["question"],
                answer=item["answer"],
                images=item.get("images", []),
                category=item.get("category", "product_qa"),
                use_cache=use_cache,
            )
            logger.info(f"  → 评分: {result.score}/5 | {result.reasoning}")
            results.append(result)

        return results
