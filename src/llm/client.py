"""
LLM 调用客户端
使用 OpenAI 兼容格式调用 Qwen 系列大模型（通过 DashScope API）

支持：
- 普通文本对话（Qwen3.5-122B）
- 多模态图文理解（Qwen-VL）
- 流式/非流式输出
"""
from typing import List, Dict, Optional
import json
from openai import OpenAI
from loguru import logger

from src.config import (
    API_KEY, API_BASE_URL,
    LLM_MODEL, VLM_MODEL,
    LLM_TEMPERATURE, LLM_MAX_TOKENS, LLM_TOP_P,
)


class LLMClient:
    """
    大模型调用客户端

    基于 OpenAI SDK 的兼容接口，支持调用 DashScope 上的 Qwen 系列模型。
    统一封装文本对话和多模态对话，提供简洁的调用接口。
    """

    def __init__(self):
        """初始化 OpenAI 兼容客户端"""
        if not API_KEY:
            raise ValueError(
                "API_KEY 未配置！请在 .env 文件中设置 DASHSCOPE_API_KEY"
            )

        self.client = OpenAI(
            api_key=API_KEY,
            base_url=API_BASE_URL,
        )
        logger.info(f"LLM 客户端初始化完成 | base_url={API_BASE_URL}")
        logger.info(f"  LLM 模型: {LLM_MODEL}")
        logger.info(f"  VLM 模型: {VLM_MODEL}")

    def chat(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        文本对话接口

        Args:
            user_message: 用户输入文本
            system_prompt: 系统提示词（角色设定）
            history: 对话历史 [{"role": "user/assistant", "content": "..."}]
            temperature: 温度参数（越低回答越稳定）
            max_tokens: 最大输出 token 数

        Returns:
            模型回复文本
        """
        messages = []

        # 添加系统提示词
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 添加对话历史
        if history:
            messages.extend(history)

        # 添加当前用户消息
        messages.append({"role": "user", "content": user_message})

        try:
            response = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=temperature or LLM_TEMPERATURE,
                max_tokens=max_tokens or LLM_MAX_TOKENS,
                top_p=LLM_TOP_P,
            )
            result = response.choices[0].message.content
            logger.debug(f"LLM 响应 ({len(result)} 字): {result[:100]}...")
            return result

        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            raise

    def chat_with_context(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[str]] = None,
    ) -> str:
        """
        RAG 增强对话接口

        将检索到的上下文注入 prompt，让模型基于知识库内容回答问题。

        Args:
            question: 用户问题
            context: RAG 检索到的相关文档内容
            system_prompt: 系统提示词
            images: 相关图片文件名列表（用于在回答中引用）

        Returns:
            模型回复文本
        """
        # 默认系统提示词（含 CoT + 幻觉抑制）
        if not system_prompt:
            system_prompt = (
                "你是一个专业的产品客服智能体，负责根据产品使用手册为用户解答问题。\n\n"
                "## 思考流程（请在心中按此步骤推理，但不要在回答中展示推理过程）\n"
                "1. 分析用户问题的核心意图，识别涉及的产品和功能\n"
                "2. 在参考资料中逐条查找与问题相关的内容\n"
                "3. 综合多条参考资料组织回答，确保覆盖所有要点\n"
                "4. 检查回答中的每个事实是否都有参考资料支撑\n"
                "5. 选择与回答内容直接相关的图片进行引用\n\n"
                "## 回答要求\n"
                "1. **严格基于参考资料**：所有回答必须来自提供的手册内容。如果参考资料中找不到答案，"
                "请明确说明「根据现有手册资料，暂未找到相关信息」，绝不编造\n"
                "2. **结构化输出**：使用分点、分步骤的格式组织回答，让用户易于理解和操作\n"
                "3. **详细具体**：提供完整的操作步骤、注意事项和安全提示\n"
                "4. **图片引用**：当参考资料中有 [IMG:图片名] 标记时，在回答的对应位置使用 <PIC> 标记引用该图片。"
                "每个 <PIC> 按顺序对应图片列表中的一张图片。只引用参考资料中出现过的图片，"
                "确保图片与上下文内容直接相关\n"
                "5. **安全提示**：涉及安全操作时，务必用醒目方式强调警告和注意事项\n"
                "6. **语言匹配**：用户用中文提问则用中文回答，用英文提问则用英文回答\n"
                "7. **信息不足时**：诚实说明参考资料不足以完整回答该问题，并建议用户查阅完整手册或联系客服\n\n"
                "## 回答格式\n"
                "先给出一句话总结，再展开详细内容（分步骤/分要点），在需要配图的地方插入 <PIC> 标记。\n"
            )

        # 构建带上下文的用户消息
        image_hint = ""
        if images:
            image_hint = (
                f"\n\n可引用的图片（按顺序对应参考资料中的 [IMG:xxx] 标记）："
                f"\n{json.dumps(images, ensure_ascii=False)}"
            )

        user_message = (
            f"参考资料：\n{context}\n"
            f"{image_hint}\n\n"
            f"用户问题：{question}"
        )

        return self.chat(
            user_message=user_message,
            system_prompt=system_prompt,
        )

    def chat_with_image(
        self,
        user_message: str,
        image_url: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """
        多模态图文对话接口（使用 VLM 模型）

        Args:
            user_message: 用户输入文本
            image_url: 图片 URL 或 Base64 data URI
            system_prompt: 系统提示词

        Returns:
            模型回复文本
        """
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        # 多模态消息格式（OpenAI vision 格式）
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": image_url}
                },
                {
                    "type": "text",
                    "text": user_message
                }
            ]
        })

        try:
            response = self.client.chat.completions.create(
                model=VLM_MODEL,
                messages=messages,
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )
            result = response.choices[0].message.content
            logger.debug(f"VLM 响应 ({len(result)} 字): {result[:100]}...")
            return result

        except Exception as e:
            logger.error(f"VLM 调用失败: {e}")
            raise


# ==================== 便捷单例 ====================

_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """获取 LLM 客户端单例"""
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
