<p align="center">
  <b>RAG + KG + RL 后训练 —图文问答agent</b>
</p>

---

## 📌 项目简介

本项目是一个**多产品、多模态智能客服系统**，能够理解用户的文字与图片提问，从图文产品手册和售后规则知识库中检索证据，生成结构化、有据可依的专业回答。

系统采用三层协作架构：

```
用户问题（文字/图片）
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│   意图路由器 — 自动识别问题类型，分发到对应子系统       │
└──────────┬──────────────────┬──────────────────┬────────┘
           │                  │                  │
   ┌───────▼───────┐  ┌──────▼───────┐  ┌──────▼───────┐
   │  RAG 检索引擎  │  │  KG 规则引擎  │  │  通用对话    │
   │ 向量+BM25+RRF │  │ 实体→规则推理 │  │  闲聊兜底    │
   └───────┬───────┘  └──────┬───────┘  └──────┬───────┘
           │                  │                  │
           └─────────┬────────┘──────────────────┘
                     ▼
              LLM 生成回答（本地 / API）
                     │
              ┌──────▼──────┐
              │ 结构化输出   │
              │ + 图片引用   │
              └─────────────┘
```

**亮点**：项目不仅是一个 RAG 应用，更在 **后训练/RL 对齐** 方面做了深度探索——实现了 SFT / DPO / GRPO / GSPO 四种后训练策略的完整训练-评测流水线，用于优化小模型在客服场景下的策略行为。

---

## 🏗️ 系统架构

### 三层协作

| 子系统                  | 职责                                                 | 技术方案                                                       |
| ----------------------- | ---------------------------------------------------- | -------------------------------------------------------------- |
| **RAG 检索**      | 从产品手册中检索证据，支持图文联合                   | 向量（bge-m3） + BM25 混合检索 → RRF 融合 → VLM 图片描述注入 |
| **KG / 规则引擎** | 结构化约束：型号关系、配件兼容、故障码、售后政策     | 实体提取 → 规则匹配 → 冲突消解 → 可解释推理                 |
| **后训练 / RL**   | 优化模型策略：工具选择、证据引用、格式对齐、幻觉抑制 | SFT → DPO / GRPO / GSPO，多维 Reward 驱动                     |

### 原始数据规模

| 维度     | 规模                                            |
| -------- | ----------------------------------------------- |
| 产品手册 | 60+ 份（电钻、冰箱、相机、健身器材、VR 头显等） |
| 文本量   | ~70 万字                                        |
| 插图     | ~5000 张                                        |
| 售后规则 | 30 条结构化规则                                 |
| 支持语言 | 中文 + 英文                                     |

基于上述资料，通过大模型构造规则判定样本，并进一步生成高质量指令样本。

---

## 🔧 核心能力

### 1. 多模态理解

- 用户可同时发送文字和图片提问
- VLM（Qwen3.5）自动生成图片描述，参与检索与回答
- 回答中可引用手册插图（`<PIC>` 标记），做到「图文并茂」

### 2. 混合检索 (RAG)

```
Query → [意图分类] → product_qa / aftersales / general
                          │
                    ┌──────▼──────┐
                    │ 向量检索     │ bge-m3 embedding → ChromaDB
                    │ + BM25      │ jieba 分词 → BM25Okapi
                    │ → RRF 融合   │ 倒数排名融合
                    └──────┬──────┘
                           ▼
                   Top-K chunks + 相关图片
```

### 3. 知识图谱 & 规则推理

- 型号兼容性："DCB107 充电器能给 DCB200 电池充电吗？"
- 故障诊断："冰箱不制冷是什么原因？" → 规则树推理
- 售后政策："保修期多久？" → 结构化规则判断

### 4. 后训练 & RL 对齐

本项目实现了完整的 **后训练实验平台**，在真实客服场景中对比 4 种后训练策略：

| 问题                     | 根因                 | RL Reward 信号                              |
| ------------------------ | -------------------- | ------------------------------------------- |
| 模型无视检索结果自行编造 | 策略未学会 grounding | Grounding Reward：ROUGE-L + keyword overlap |
| 应该查知识图谱却走 RAG   | 工具路由策略偏差     | Tool Selection Reward：三分类匹配           |
| 售后规则判断错误         | 未学会结构化推理     | Rule Accuracy Reward：极性判断 + 关键词覆盖 |
| 回答无结构、不引用图片   | 格式/可读性差        | Readability + Image Relevance Reward        |

### 训练流水线

```
                          ┌──────────────────────────────────────────────┐
                          │         Composite Reward (6 维信号)          │
                          │  correctness · grounding · tool_selection   │
                          │  rule_accuracy · image_relevance · readability │
                          └────────────┬────────────────┬───────────────┘
                                       │                │
              ┌────────────────────────▼──┐    ┌───────▼────────────────────┐
              │      GRPO (token-level RL)  │    │   GSPO (sequence-level RL)  │
              │  sample K → reward →       │    │  sample K → reward →       │
              │  token 级优势 → policy grad │    │  序列级 ratio → clip → 更新 │
              └────────────┬──────────────┘    └───────┬────────────────────┘
                           │                           │
    ┌──────────────────────▼───────────────────────────▼──────────────────┐
    │                     SFT (LoRA 格式对齐基线)                         │
    │         Qwen3.5-4B + LoRA → 学会结构化回答、引用图片等              │
    └───────────────────────────────┬─────────────────────────────────────┘
                                    │
              ┌─────────────────────▼──────────────────────┐
              │     DPO (离线偏好优化)                       │
              │  chosen/rejected 偏好对 → 直接策略优化       │
              └────────────────────────────────────────────┘
                                    │
              ┌─────────────────────▼──────────────────────┐
              │   run_eval --compare (5-way 效果对比)       │
              │   Base vs SFT vs DPO vs GRPO vs GSPO       │
              └────────────────────────────────────────────┘
```

### 四种算法

#### SFT — 监督微调（基线）

使模型对齐客服回答格式（结构化、分点、引用图片）。

```bash
python -m src.training.sft_train \
    --model Qwen/Qwen3.5-4B \
    --data data/training/sft/sft_data.json \
    --epochs 3 --lr 2e-4 --use-4bit
```

#### DPO — Direct Preference Optimization

使用预生成的 chosen / rejected 偏好对，无需在线采样或 reward model。

```bash
python -m src.training.dpo_train \
    --sft-model models/finetuned/sft \
    --data data/training/dpo/dpo_train.json \
    --beta 0.1 --lr 5e-5 --use-4bit
```

#### GRPO — Group Relative Policy Optimization

DeepSeek-R1 提出——**不需要独立 reward model**，用组内多次采样的相对优势估计策略梯度：

```
对每个 prompt:
  1. 采样 group_size 个回答
  2. 用 CompositeReward (6 维) 对每个回答打分
  3. 组内归一化 reward → 相对优势
  4. 优势加权的策略梯度更新
```

```bash
python -m src.training.grpo_train \
    --sft-model models/finetuned/sft \
    --group-size 4 --kl-coef 0.05 --lr 1e-5 --use-4bit
```

#### GSPO — Group Sequence Policy Optimization

Qwen3 提出的序列级 RL 方法。关键创新：**将重要性比率从 token 级别提升到序列级别**，在序列层面执行裁剪和优化：

```
对每个 prompt:
  1. 采样 group_size 个回答 {y_i}
  2. 用 CompositeReward 打分 → 组内归一化 → 相对优势 Â_i
  3. 计算序列级重要性比率 s_i(θ)（长度归一化 log-ratio）
  4. PPO-style clipped objective → 更新策略
```

```bash
python -m src.training.gspo_train \
    --sft-model models/finetuned/sft \
    --group-size 8 --clip-epsilon 0.2 \
    --lr 5e-6 --iterations 3 --use-4bit
```

### Reward 函数设计

所有 RL 方法共享统一的 **CompositeReward** 多维评分：

```
r = 0.25 × correctness + 0.20 × grounding + 0.15 × tool_sel
  + 0.20 × rule_acc    + 0.10 × img_rel   + 0.10 × readability
```

| 维度                      | 计算方法                 | 作用                          |
| ------------------------- | ------------------------ | ----------------------------- |
| **Correctness**     | LLM Judge / 规则近似     | 回答正确性                    |
| **Grounding**       | ROUGE-L + 关键词 overlap | 是否基于参考资料（抑制幻觉）  |
| **Tool Selection**  | 规则三分类匹配           | 工具路由正确性（RAG/KG/通用） |
| **Rule Accuracy**   | 关键词提取 + 极性判断    | 售后规则判断准确性            |
| **Image Relevance** | 引用标记检测             | 图片引用相关性                |
| **Readability**     | 结构化/长度/格式检测     | 可读性                        |

---

## 🚀 快速开始

### 环境要求

- Python 3.10+
- 推荐显存：36GB+（RL 训练）；12GB+（仅推理）

### 1. 安装依赖

```bash
conda create -n agent python=3.10
conda activate agent
pip install -r requirements.txt
copy .env.example .env   # 配置 API Key
```

### 2. 模型选型

| 用途           | 模型                | 说明                      |
| -------------- | ------------------- | ------------------------- |
| LLM / VLM 推理 | `Qwen/Qwen3.5-4B` | 文本对话 + 多模态图片理解 |
| RL 微调基座    | `Qwen/Qwen3.5-4B` | LoRA / QLoRA 微调         |
| Embedding      | `BAAI/bge-m3`     | 中英文向量化              |

### 3. 构建知识库

```bash
python -m src.build_knowledge_base        # 解析手册 → 向量化 → 入库
python -m src.build_knowledge_base --stats # 查看统计
```

### 4. 启动服务

```bash
python -m src.api.server
# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### 5. 训练 & 对比（可选）

```bash
# Step 1: SFT 格式对齐
python -m src.training.data_generator --mode sft --limit 20
python -m src.training.sft_train --use-4bit

# Step 2: 三种 RL/偏好优化（可全部运行，最终对比）
python -m src.training.dpo_train --use-4bit                          # DPO
python -m src.training.grpo_train --use-4bit --group-size 4          # GRPO
python -m src.training.gspo_train --use-4bit --group-size 8          # GSPO

# Step 3: 五模型对比
python -m src.training.run_eval --compare
```

---

## 📡 API 文档

### POST /chat

多模态对话接口，支持文本和图片输入。

| 字段            | 类型   | 必填 | 说明                 |
| --------------- | ------ | ---- | -------------------- |
| text            | string | 是   | 用户问题文本         |
| image           | string | 否   | Base64 编码的图片    |
| conversation_id | string | 否   | 会话ID，用于多轮对话 |

```json
// 请求
{ "text": "我的DCB107充电器指示灯一直闪烁是什么意思？" }

// 响应
{
    "answer": "DCB107 充电器指示灯闪烁含义：\n1. 持续闪烁：正在充电 <PIC>\n2. 常亮：已充满 <PIC> ...",
    "images": ["drill0_04", "drill0_05"],
    "sources": ["电钻手册 - 充电指示"],
    "intent": "product_qa"
}
```

---

## 📁 项目结构

```
Agent/
├── src/
│   ├── rag/                    # 📚 检索增强生成
│   │   ├── pipeline.py         #   混合检索管线（意图路由 + RRF 融合）
│   │   ├── manual_parser.py    #   手册解析器（文字 + 图片提取）
│   │   ├── vector_store.py     #   向量数据库（ChromaDB）
│   │   ├── image_describer.py  #   VLM 图片描述生成
│   │   └── image_indexer.py    #   图片索引管理
│   │
│   ├── kg/                     # 🧠 知识图谱 & 规则引擎
│   │   ├── schema.py           #   图谱 Schema 和预置规则
│   │   ├── rule_engine.py      #   规则推理引擎
│   │   └── graph_builder.py    #   图谱构建器
│   │
│   ├── training/               # 🔬 后训练 / RL
│   │   ├── reward_model.py     #   多维 Reward（6 维 CompositeReward）
│   │   ├── sft_train.py        #   SFT LoRA 微调
│   │   ├── dpo_train.py        #   DPO 偏好优化
│   │   ├── grpo_train.py       #   GRPO (DeepSeek-R1, token-level)
│   │   ├── gspo_train.py       #   GSPO (Qwen3, sequence-level)
│   │   ├── data_generator.py   #   训练数据生成（SFT/DPO）
│   │   ├── run_eval.py         #   多算法效果对比评测
│   │   ├── local_inference.py  #   本地模型推理
│   │   └── train_config.py     #   训练配置中心
│   │
│   ├── evaluation/             # 📊 评测体系
│   │   ├── llm_judge.py        #   LLM-as-Judge 评分
│   │   ├── retrieval_eval.py   #   检索质量评估
│   │   └── report.py           #   评测报告生成
│   │
│   ├── llm/client.py           # LLM 客户端（API 调用）
│   ├── api/server.py           # FastAPI 服务端
│   ├── config.py               # 全局配置
│   └── build_knowledge_base.py # 知识库构建入口
│
├── 手册/                       # 产品手册原文件
├── knowledge_base/             # 构建后的知识库
├── data/rules/                 # 售后规则 JSON
├── models/                     # 微调模型输出
└── requirements.txt
```

---

## 🔧 技术栈

| 层次       | 技术选型                           |
| ---------- | ---------------------------------- |
| LLM / VLM  | Qwen3.5-4B（统一多模态）           |
| 微调基座   | Qwen3.5-4B (LoRA/QLoRA)            |
| RL 训练    | DPO+TRL GRPOTrainer + GSPO         |
| 微调框架   | Transformers + PEFT + TRL          |
| Embedding  | BAAI/bge-m3（中英文双语，1024 维） |
| 向量数据库 | ChromaDB ≥0.5.4                   |
| 关键词检索 | BM25Okapi + jieba 中文分词         |
| Web 服务   | FastAPI + Uvicorn                  |
| 日志       | Loguru                             |

---

## 📊 评测体系

| 评测维度       | 方法                                                | 对应文件                         |
| -------------- | --------------------------------------------------- | -------------------------------- |
| 训练效果       | Grounding / Tool Selection / Rule Accuracy / Reward | `training/reward_model.py`     |
| 多算法对比     | Base vs SFT vs DPO vs GRPO vs GSPO                  | `training/run_eval.py`         |
| 端到端回答质量 | LLM-as-Judge，1-5 分标准                            | `evaluation/llm_judge.py`      |
| 检索召回率     | Recall@K / MRR                                      | `evaluation/retrieval_eval.py` |
| 批量评测       | 自动答题 + 报告                                     | `evaluation/report.py`         |

---

## 📄 许可证

本项目基于 MIT 许可证开源。

---
