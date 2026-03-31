"""
SFT + DPO 训练数据生成器

功能：
1. SFT 数据：从手册 chunk 自动生成 QA 对
2. DPO 偏好数据：生成 chosen/rejected 对
3. 工具选择标注：自动标注 RAG vs 通用客服

使用方法：
    # 生成 SFT 数据
    python -m src.training.data_generator --mode sft --limit 10

    # 生成 DPO 偏好数据
    python -m src.training.data_generator --mode dpo --limit 10

    # 全量生成
    python -m src.training.data_generator --mode all
"""
import json
import time
import random
import argparse
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.training.train_config import (
    SFT_DATA_DIR, DPO_DATA_DIR,
    DataGenConfig, CUSTOMER_SERVICE_SYSTEM_PROMPT,
    ensure_training_dirs,
)
from src.config import (
    VECTOR_DB_DIR, VECTOR_DB_COLLECTION,
    GENERAL_CS_KEYWORDS,
)


# ==================== 数据结构 ====================

@dataclass
class SFTSample:
    """SFT 训练样本"""
    instruction: str     # 用户问题
    input: str           # 上下文（手册内容）
    output: str          # 标准回答
    source: str          # 来源手册名
    tool_label: str      # 工具标签: "RAG" | "GENERAL"


@dataclass
class DPOSample:
    """DPO 偏好训练样本"""
    prompt: str          # 用户问题 + 上下文
    chosen: str          # 好回答
    rejected: str        # 坏回答
    rejected_type: str   # rejected 类型: hallucination/incomplete/unstructured
    source: str          # 来源手册名


# ==================== Prompt 模板 ====================

QA_GENERATION_PROMPT = """你是一个数据标注专家。请根据以下产品手册段落，生成{n}个用户可能会问客服的问题，以及基于手册内容的标准回答。

## 手册段落
来源: {manual_name}
章节: {section}

{chunk_text}

## 要求
1. 问题应自然多样，覆盖段落中不同的信息点
2. 回答必须严格基于给定段落，不编造
3. 回答应结构化（分步骤/分点），详细具体
4. 如果段落中提到图片，在回答对应位置加入 <PIC> 标记

## 输出格式
请严格按以下 JSON 数组格式输出，不要输出其他内容：
```json
[
  {{
    "question": "用户问题1",
    "answer": "基于手册的标准回答1"
  }},
  {{
    "question": "用户问题2",
    "answer": "基于手册的标准回答2"
  }}
]
```"""

REJECTED_HALLUCINATION_PROMPT = """你是一个数据标注专家。请回答以下问题，但你**不能**参考任何手册资料，请自由发挥回答。

问题：{question}

要求：
1. 直接回答，不要说"根据手册"
2. 可以编造看似合理但未经验证的内容
3. 保持客服语气
4. 回答长度与标准答案类似（约100-300字）"""

REJECTED_INCOMPLETE_PROMPT = """你是一个客服，请简短回答以下问题。

参考资料（只有部分信息）：
{partial_context}

问题：{question}

要求：
1. 只根据给出的部分资料回答
2. 回答要故意不完整，遗漏关键步骤
3. 不使用分点/分步骤格式
4. 长度控制在50字以内"""

REJECTED_UNSTRUCTURED_PROMPT = """请回答以下问题，但要用一段连续的、混乱的文字来写，不要分点或分步骤。

参考资料：
{context}

问题：{question}

要求：
1. 用一大段话回答，不要编号/分点
2. 语句之间缺少逻辑连接
3. 包含一些口语化、不专业的表达
4. 信息顺序打乱"""

GENERAL_CS_QA_TEMPLATES = [
    {
        "question": "请问支持7天无理由退换货吗？",
        "answer": "尊敬的用户您好！一般情况下，我们支持7天无理由退换货服务。具体退换货政策如下：\n\n1. **退换时限**：自签收之日起7天内\n2. **退换条件**：商品保持完好，不影响二次销售\n3. **运费说明**：因质量问题退换，运费由商家承担；非质量问题退换，运费由您承担\n4. **退款时效**：退款将在收到退回商品并验收后3-5个工作日内原路退回\n\n如有特殊情况，建议联系人工客服为您进一步处理。"
    },
    {
        "question": "我的商品出了质量问题，怎么申请售后？",
        "answer": "尊敬的用户您好！如您遇到商品质量问题，可按以下步骤申请售后：\n\n1. **联系客服**：通过在线客服或电话客服描述问题\n2. **提供凭证**：拍摄商品问题照片/视频作为凭证\n3. **确认方案**：客服会为您确认维修、换货或退货方案\n4. **寄回商品**：按指引寄回商品，质量问题运费由我们承担\n5. **处理完成**：收到商品后1-3个工作日内完成处理\n\n保修期内的质量问题，均提供免费维修或换新服务。"
    },
    {
        "question": "快递到了但是我不在家怎么办？",
        "answer": "尊敬的用户您好！如果快递送达时您不在家，有以下几种处理方式：\n\n1. **快递柜/驿站**：快递员可能将包裹放入附近的快递柜或驿站，请注意查看短信通知\n2. **二次配送**：您可以联系快递员协商二次配送时间\n3. **指定代收**：可以提前在订单中设置代收人信息\n4. **修改地址**：如长期不在，可联系客服修改配送地址\n\n建议下单时填写准确的收货信息和可联系的电话号码。"
    },
    {
        "question": "可以开发票吗？",
        "answer": "尊敬的用户您好！我们支持开具发票，具体说明如下：\n\n1. **发票类型**：可开具电子发票（增值税普通发票）\n2. **申请方式**：在订单详情中点击"申请发票"即可\n3. **开具时限**：通常在申请后1-3个工作日内开具\n4. **抬头修改**：支持个人和企业抬头，如需修改请在发货前联系客服\n5. **接收方式**：电子发票将发送至您的注册邮箱\n\n如需增值税专用发票，请联系人工客服提供相关资质信息。"
    },
    {
        "question": "我要投诉！商品和描述不一样！",
        "answer": "尊敬的用户，非常抱歉给您带来了不好的购物体验！我们非常重视您的反馈，请按以下方式处理：\n\n1. **保留证据**：请拍摄商品实物照片，与商品详情页截图一并保留\n2. **联系客服**：通过在线客服提交投诉，附上照片证据\n3. **处理方案**：\n   - 商品与描述不符，支持退货退款\n   - 运费由商家承担\n   - 如造成损失，可申请合理赔偿\n4. **处理时效**：投诉将在24小时内得到回复\n\n我们会认真核实情况，给您一个满意的解决方案。"
    },
]


# ==================== 数据生成器 ====================

class DataGenerator:
    """训练数据生成器"""

    def __init__(self, config: DataGenConfig = None):
        self.config = config or DataGenConfig()
        self._llm = None

    @property
    def llm(self):
        """懒加载 LLM 客户端"""
        if self._llm is None:
            from src.llm.client import get_llm_client
            self._llm = get_llm_client()
        return self._llm

    # ============ SFT 数据生成 ============

    def generate_sft_data(
        self,
        limit: Optional[int] = None,
        output_path: Optional[Path] = None,
    ) -> List[SFTSample]:
        """
        生成 SFT 训练数据

        从 ChromaDB 中读取手册 chunk，调用 LLM 生成 QA 对

        Args:
            limit: 限制处理的 chunk 数量（调试用）
            output_path: 输出文件路径

        Returns:
            SFT 训练样本列表
        """
        ensure_training_dirs()

        # 1. 加载手册 chunks
        chunks = self._load_chunks_from_db()
        if limit:
            chunks = chunks[:limit]
        logger.info(f"加载 {len(chunks)} 个手册 chunk，开始生成 QA 数据...")

        # 2. 为每个 chunk 生成 QA 对
        all_samples: List[SFTSample] = []
        failed_count = 0

        for i, chunk in enumerate(tqdm(chunks, desc="生成 SFT 数据")):
            try:
                qa_pairs = self._generate_qa_from_chunk(chunk)
                for qa in qa_pairs:
                    sample = SFTSample(
                        instruction=qa["question"],
                        input=chunk["text"],
                        output=qa["answer"],
                        source=chunk["manual_name"],
                        tool_label="RAG",
                    )
                    all_samples.append(sample)

                # API 限流保护
                time.sleep(self.config.api_delay)

            except Exception as e:
                failed_count += 1
                logger.warning(f"Chunk {i} 生成失败: {e}")
                continue

        # 3. 添加通用客服 QA 数据
        general_samples = self._generate_general_cs_data()
        all_samples.extend(general_samples)

        logger.info(
            f"SFT 数据生成完成: {len(all_samples)} 条 "
            f"(产品QA: {len(all_samples) - len(general_samples)}, "
            f"通用客服: {len(general_samples)}, "
            f"失败: {failed_count})"
        )

        # 4. 保存
        if output_path is None:
            output_path = SFT_DATA_DIR / "sft_data.json"
        self._save_samples(all_samples, output_path)

        return all_samples

    def _generate_qa_from_chunk(self, chunk: Dict) -> List[Dict]:
        """从单个 chunk 生成 QA 对"""
        prompt = QA_GENERATION_PROMPT.format(
            n=self.config.qa_per_chunk,
            manual_name=chunk["manual_name"],
            section=chunk.get("section", ""),
            chunk_text=chunk["text"][:1500],  # 截断过长的 chunk
        )

        response = self.llm.chat(
            user_message=prompt,
            temperature=self.config.api_temperature,
            max_tokens=self.config.api_max_tokens,
        )

        # 解析 JSON 响应
        qa_pairs = self._parse_json_response(response)

        # 质量过滤
        filtered = []
        for qa in qa_pairs:
            q = qa.get("question", "")
            a = qa.get("answer", "")
            if (self.config.min_question_length <= len(q) <= self.config.max_question_length
                    and self.config.min_answer_length <= len(a) <= self.config.max_answer_length):
                filtered.append(qa)

        return filtered

    def _generate_general_cs_data(self) -> List[SFTSample]:
        """生成通用客服 QA 数据（基于模板 + 变体）"""
        samples = []
        for template in GENERAL_CS_QA_TEMPLATES:
            sample = SFTSample(
                instruction=template["question"],
                input="",  # 通用客服不需要 context
                output=template["answer"],
                source="general_cs_template",
                tool_label="GENERAL",
            )
            samples.append(sample)

        logger.info(f"生成 {len(samples)} 条通用客服模板数据")
        return samples

    # ============ DPO 数据生成 ============

    def generate_dpo_data(
        self,
        sft_data_path: Optional[Path] = None,
        limit: Optional[int] = None,
        output_path: Optional[Path] = None,
    ) -> List[DPOSample]:
        """
        生成 DPO 偏好训练数据

        基于 SFT 数据，为每个 QA 生成 rejected 回答

        Args:
            sft_data_path: SFT 数据路径（用其中的 chosen 作为好回答）
            limit: 限制生成数量
            output_path: 输出文件路径

        Returns:
            DPO 训练样本列表
        """
        ensure_training_dirs()

        # 加载 SFT 数据作为 chosen 来源
        if sft_data_path is None:
            sft_data_path = SFT_DATA_DIR / "sft_data.json"

        if not sft_data_path.exists():
            logger.error(f"SFT 数据不存在: {sft_data_path}，请先运行 --mode sft")
            return []

        with open(sft_data_path, "r", encoding="utf-8") as f:
            sft_samples = json.load(f)

        # 只对产品 QA 数据生成 DPO（通用客服跳过）
        product_samples = [s for s in sft_samples if s.get("tool_label") == "RAG"]
        if limit:
            product_samples = product_samples[:limit]

        logger.info(f"基于 {len(product_samples)} 条 SFT 数据生成 DPO 偏好数据...")

        all_dpo: List[DPOSample] = []
        rejected_types = self.config.rejected_types

        for i, sft in enumerate(tqdm(product_samples, desc="生成 DPO 数据")):
            try:
                # 轮流使用不同的 rejected 生成策略
                reject_type = rejected_types[i % len(rejected_types)]

                rejected = self._generate_rejected(
                    question=sft["instruction"],
                    context=sft["input"],
                    reject_type=reject_type,
                )

                if rejected:
                    # prompt 包含系统提示 + context + question
                    prompt = self._format_dpo_prompt(
                        question=sft["instruction"],
                        context=sft["input"],
                    )

                    dpo_sample = DPOSample(
                        prompt=prompt,
                        chosen=sft["output"],
                        rejected=rejected,
                        rejected_type=reject_type,
                        source=sft.get("source", ""),
                    )
                    all_dpo.append(dpo_sample)

                # API 限流
                time.sleep(self.config.api_delay)

            except Exception as e:
                logger.warning(f"DPO 样本 {i} 生成失败: {e}")
                continue

        logger.info(f"DPO 数据生成完成: {len(all_dpo)} 条偏好对")

        # 保存
        if output_path is None:
            output_path = DPO_DATA_DIR / "dpo_data.json"
        self._save_samples(all_dpo, output_path)

        return all_dpo

    def _generate_rejected(
        self,
        question: str,
        context: str,
        reject_type: str,
    ) -> Optional[str]:
        """
        生成低质量回答（rejected）

        三种策略：
        1. hallucination: 不给 context，让模型自由编造
        2. incomplete: 给部分 context，要求简短回答
        3. unstructured: 给完整 context，但要求混乱格式
        """
        try:
            if reject_type == "hallucination":
                prompt = REJECTED_HALLUCINATION_PROMPT.format(
                    question=question,
                )
            elif reject_type == "incomplete":
                # 只给 context 的前 1/3
                partial = context[:len(context) // 3]
                prompt = REJECTED_INCOMPLETE_PROMPT.format(
                    partial_context=partial,
                    question=question,
                )
            elif reject_type == "unstructured":
                prompt = REJECTED_UNSTRUCTURED_PROMPT.format(
                    context=context[:800],
                    question=question,
                )
            else:
                return None

            response = self.llm.chat(
                user_message=prompt,
                temperature=0.9,  # 高温度增加变化
                max_tokens=512,
            )
            return response.strip()

        except Exception as e:
            logger.warning(f"Rejected 生成失败 ({reject_type}): {e}")
            return None

    def _format_dpo_prompt(self, question: str, context: str) -> str:
        """构建 DPO 的 prompt（与推理时一致）"""
        return (
            f"参考资料：\n{context[:1000]}\n\n"
            f"用户问题：{question}"
        )

    # ============ 工具方法 ============

    def _load_chunks_from_db(self) -> List[Dict]:
        """从 ChromaDB 加载所有手册 chunks"""
        import chromadb

        client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))
        collection = client.get_collection(VECTOR_DB_COLLECTION)

        total = collection.count()
        logger.info(f"ChromaDB 中共 {total} 条文档")

        all_chunks = []
        batch_size = 500
        for offset in range(0, total, batch_size):
            result = collection.get(
                offset=offset,
                limit=batch_size,
                include=["documents", "metadatas"],
            )
            for doc, meta in zip(result["documents"], result["metadatas"]):
                all_chunks.append({
                    "text": doc,
                    "manual_name": meta.get("manual_name", ""),
                    "section": meta.get("section", ""),
                    "chunk_id": meta.get("chunk_id", 0),
                    "language": meta.get("language", "zh"),
                })

        # 打乱顺序，避免同一手册的 chunk 集中
        random.shuffle(all_chunks)
        return all_chunks

    def _parse_json_response(self, response: str) -> List[Dict]:
        """解析 LLM 返回的 JSON"""
        import re

        # 尝试提取 JSON 代码块
        json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', response, re.DOTALL)
        if json_match:
            json_str = json_match.group(1).strip()
        else:
            # 尝试直接找 JSON 数组
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
            else:
                json_str = response.strip()

        try:
            data = json.loads(json_str)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict):
                return [data]
            return []
        except json.JSONDecodeError as e:
            logger.warning(f"JSON 解析失败: {e}, response: {response[:200]}")
            return []

    def _save_samples(self, samples: list, path: Path):
        """保存数据到 JSON 文件"""
        path.parent.mkdir(parents=True, exist_ok=True)

        # 转换 dataclass 为 dict
        data = []
        for s in samples:
            if hasattr(s, '__dataclass_fields__'):
                data.append(asdict(s))
            elif isinstance(s, dict):
                data.append(s)
            else:
                data.append(vars(s))

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"数据已保存: {path} ({len(data)} 条)")


# ==================== CLI 入口 ====================

def main():
    parser = argparse.ArgumentParser(description="训练数据生成器")
    parser.add_argument(
        "--mode", type=str, required=True,
        choices=["sft", "dpo", "all"],
        help="生成模式: sft=SFT数据, dpo=DPO偏好数据, all=全部",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="限制处理数量（调试用）",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="输出文件路径",
    )
    parser.add_argument(
        "--sft-data", type=str, default=None,
        help="SFT 数据路径（DPO 模式使用）",
    )
    args = parser.parse_args()

    generator = DataGenerator()

    if args.mode in ("sft", "all"):
        output = Path(args.output) if args.output else None
        generator.generate_sft_data(limit=args.limit, output_path=output)

    if args.mode in ("dpo", "all"):
        sft_path = Path(args.sft_data) if args.sft_data else None
        output = Path(args.output) if args.output and args.mode == "dpo" else None
        generator.generate_dpo_data(
            sft_data_path=sft_path,
            limit=args.limit,
            output_path=output,
        )


if __name__ == "__main__":
    main()
