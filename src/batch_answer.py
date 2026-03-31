"""
批量答题脚本
读取 question_public.csv，逐题调用 RAG Pipeline 生成回答，
输出 submission.csv 用于提交评分

输出格式（与竞赛要求对齐）：
    id,ret
    64,"使用吹风机时需佩戴以下防护装备 <PIC>",["Blower_01", "Blower_02"]

使用方法：
    python -m src.batch_answer
    python -m src.batch_answer --start 1 --end 50    # 只处理部分题目
    python -m src.batch_answer --question-id 64       # 处理单个题目
"""
import re
import sys
import csv
import json
import argparse
from pathlib import Path
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import QUESTION_FILE, OUTPUT_DIR, ensure_dirs
from src.rag.pipeline import get_rag_pipeline


def load_questions(file_path: Path) -> list:
    """加载题目文件"""
    questions = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            questions.append({
                "id": int(row["id"]),
                "question": row["question"].strip().strip('"'),
            })
    logger.info(f"加载 {len(questions)} 道题目")
    return questions


def format_answer(answer_text: str, images: list) -> str:
    """
    格式化回答为竞赛提交格式

    竞赛格式：
        "回答文本 <PIC> 更多文本 <PIC>",["img1", "img2"]

    其中 <PIC> 按顺序对应图片列表中的图片。
    如果模型回答中已有 <PIC> 标记，使用回答中的图片引用顺序；
    如果没有 <PIC> 但有关联图片，在末尾追加。
    """
    # 清理回答文本中的多余空行和格式
    answer_text = answer_text.strip()

    # 统计回答中的 <PIC> 数量
    pic_count = len(re.findall(r'<PIC>', answer_text))

    if images and pic_count == 0:
        # 模型没有插入 <PIC>，在末尾追加图片引用
        answer_text = answer_text + " " + " ".join(["<PIC>"] * len(images))

    if images:
        # 格式: "answer text",["img1","img2"]
        img_json = json.dumps(images, ensure_ascii=False)
        return f'"{answer_text}",{img_json}'
    else:
        # 无图片时只输出文本
        return f'"{answer_text}"'


def answer_questions(
    questions: list,
    start_id: int = None,
    end_id: int = None,
    single_id: int = None,
) -> list:
    """批量回答问题"""
    pipeline = get_rag_pipeline()
    results = []

    # 过滤题目范围
    if single_id is not None:
        filtered = [q for q in questions if q["id"] == single_id]
    elif start_id is not None or end_id is not None:
        s = start_id or 0
        e = end_id or 99999
        filtered = [q for q in questions if s <= q["id"] <= e]
    else:
        filtered = questions

    logger.info(f"开始处理 {len(filtered)} 道题目...")

    for q in tqdm(filtered, desc="答题进度"):
        qid = q["id"]
        question = q["question"]

        try:
            result = pipeline.answer(question)
            answer_text = result["answer"]
            images = result.get("images", [])

            # 格式化为竞赛提交格式
            formatted = format_answer(answer_text, images)

            results.append({"id": qid, "ret": formatted})

            logger.info(f"  [ID {qid}] 意图={result['intent']} | "
                         f"图片={len(images)} | "
                         f"回答长度={len(answer_text)}")

        except Exception as e:
            logger.error(f"  [ID {qid}] 处理失败: {e}")
            results.append({
                "id": qid,
                "ret": '"抱歉，暂时无法回答您的问题，请联系人工客服。"'
            })

    return results


def save_submission(results: list, output_path: Path):
    """
    保存提交文件

    注意：因为 ret 字段已经包含引号和图片 JSON，
    不能使用标准 csv writer（会额外转义引号），需手动写入
    """
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("id,ret\n")
        for row in sorted(results, key=lambda x: x["id"]):
            f.write(f'{row["id"]},{row["ret"]}\n')

    logger.info(f"提交文件已保存: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="批量答题工具")
    parser.add_argument("--start", type=int, default=None, help="起始题目 ID")
    parser.add_argument("--end", type=int, default=None, help="结束题目 ID")
    parser.add_argument("--question-id", type=int, default=None, help="单题 ID")
    parser.add_argument("--output", type=str, default=None, help="输出文件路径")
    args = parser.parse_args()

    ensure_dirs()

    questions = load_questions(QUESTION_FILE)

    results = answer_questions(
        questions,
        start_id=args.start,
        end_id=args.end,
        single_id=args.question_id,
    )

    output_path = Path(args.output) if args.output else OUTPUT_DIR / "submission.csv"
    save_submission(results, output_path)

    logger.info(f"\n🎉 完成！共回答 {len(results)} 道题目")


if __name__ == "__main__":
    main()
