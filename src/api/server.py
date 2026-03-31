"""
FastAPI 应用入口
提供 /chat 端点，接收用户的多模态对话请求并返回智能回答

接口定义：
  POST /chat
  - 请求体：JSON 格式，包含 text（文本）和可选的 image（Base64 图片）
  - 响应体：JSON 格式，包含 answer（回答文本）和 images（关联图片列表）
"""
import base64
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from loguru import logger

# ==================== 数据模型 ====================

class ChatRequest(BaseModel):
    """用户对话请求模型"""
    text: str                              # 用户问题文本
    image: Optional[str] = None            # 可选的 Base64 编码图片
    conversation_id: Optional[str] = None  # 会话 ID（多轮对话用）

class ChatResponse(BaseModel):
    """对话响应模型"""
    answer: str                            # 回答文本（包含 <PIC> 标记）
    images: List[str] = []                 # 关联的图片文件名列表
    sources: List[str] = []                # 参考来源（手册名称 + 章节）

# ==================== FastAPI 应用 ====================

app = FastAPI(
    title="多模态客服智能体",
    description="基于 RAG 的多模态客服系统，支持文本+图片的混合查询",
    version="1.0.0"
)


@app.get("/")
async def root():
    """健康检查端点"""
    return {"status": "ok", "service": "多模态客服智能体"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    多模态对话交互端点

    处理流程：
    1. 解析用户输入（文本 + 可选图片）
    2. 意图识别与问题拆解
    3. RAG 检索相关知识
    4. LLM 生成回答
    5. 关联相关图片
    6. 返回结构化响应
    """
    logger.info(f"收到用户问题: {request.text[:100]}...")

    try:
        from src.rag.pipeline import get_rag_pipeline

        # 调用 RAG Pipeline
        pipeline = get_rag_pipeline()
        result = pipeline.answer(request.text.strip())

        return ChatResponse(
            answer=result["answer"],
            images=result.get("images", []),
            sources=result.get("sources", []),
        )

    except Exception as e:
        logger.error(f"处理请求时出错: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ==================== 启动入口 ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.server:app", host="0.0.0.0", port=8000, reload=True)
