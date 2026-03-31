"""
本地模型推理封装

加载 SFT/DPO 微调后的 LoRA 模型
用于替换 API 调用，实现本地推理

使用方法：
    from src.training.local_inference import LocalLLM

    llm = LocalLLM("models/finetuned/dpo")
    answer = llm.chat_with_context(question, context)
"""
import sys
from pathlib import Path
from typing import List, Dict, Optional
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.training.train_config import CUSTOMER_SERVICE_SYSTEM_PROMPT


class LocalLLM:
    """
    本地微调模型推理

    与 src.llm.client.LLMClient 接口兼容，
    可以直接替换 API 调用
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        max_new_tokens: int = 2048,
        temperature: float = 0.3,
        use_4bit: bool = False,
    ):
        """
        加载微调后的模型

        Args:
            model_path: 模型路径（LoRA adapter 或完整模型）
            device: 设备 ("auto", "cuda", "cpu")
            max_new_tokens: 最大生成 token 数
            temperature: 生成温度
            use_4bit: 是否使用 4-bit 量化推理
        """
        self.model_path = model_path
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._tokenizer = None
        self._device = device
        self._use_4bit = use_4bit

    def _ensure_loaded(self):
        """懒加载模型"""
        if self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"加载本地模型: {self.model_path}")

        # Tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
            padding_side="left",
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # Model
        model_kwargs = {
            "trust_remote_code": True,
            "device_map": self._device,
        }

        if self._use_4bit:
            from transformers import BitsAndBytesConfig
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16

        # 尝试加载 PEFT 模型
        try:
            from peft import AutoPeftModelForCausalLM
            self._model = AutoPeftModelForCausalLM.from_pretrained(
                self.model_path, **model_kwargs
            )
            logger.info("加载 PEFT LoRA 模型成功")
        except Exception:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path, **model_kwargs
            )
            logger.info("加载完整模型成功")

        self._model.eval()
        logger.info(f"模型加载完成，参数量: {self._model.num_parameters():,}")

    def chat(
        self,
        user_message: str,
        system_prompt: Optional[str] = None,
        history: Optional[List[Dict]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        文本对话接口（兼容 LLMClient.chat）
        """
        self._ensure_loaded()

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history:
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        return self._generate(
            messages,
            temperature=temperature or self.temperature,
            max_new_tokens=max_tokens or self.max_new_tokens,
        )

    def chat_with_context(
        self,
        question: str,
        context: str,
        system_prompt: Optional[str] = None,
        images: Optional[List[str]] = None,
    ) -> str:
        """
        RAG 增强对话接口（兼容 LLMClient.chat_with_context）
        """
        if not system_prompt:
            system_prompt = CUSTOMER_SERVICE_SYSTEM_PROMPT

        import json
        image_hint = ""
        if images:
            image_hint = f"\n\n可引用的图片：\n{json.dumps(images, ensure_ascii=False)}"

        user_message = (
            f"参考资料：\n{context}\n"
            f"{image_hint}\n\n"
            f"用户问题：{question}"
        )

        return self.chat(
            user_message=user_message,
            system_prompt=system_prompt,
        )

    def _generate(
        self,
        messages: List[Dict],
        temperature: float = 0.3,
        max_new_tokens: int = 2048,
    ) -> str:
        """
        内部生成方法

        使用 apply_chat_template 将 messages 转为模型输入
        """
        import torch

        # 使用 chat template
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self._tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(self._model.device) for k, v in inputs.items()}

        # 生成
        with torch.no_grad():
            generate_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0,
                "top_p": 0.8,
                "pad_token_id": self._tokenizer.pad_token_id,
            }
            if temperature > 0:
                generate_kwargs["temperature"] = temperature

            outputs = self._model.generate(**inputs, **generate_kwargs)

        # 解码（只取新生成的 token）
        input_length = inputs["input_ids"].shape[1]
        generated_ids = outputs[0][input_length:]
        response = self._tokenizer.decode(generated_ids, skip_special_tokens=True)

        return response.strip()


# ==================== 便捷函数 ====================

_local_llm: Optional[LocalLLM] = None


def get_local_llm(model_path: str = None) -> LocalLLM:
    """获取本地模型单例"""
    global _local_llm
    if _local_llm is None:
        if model_path is None:
            from src.training.train_config import DPO_OUTPUT_DIR
            model_path = str(DPO_OUTPUT_DIR)
        _local_llm = LocalLLM(model_path)
    return _local_llm
