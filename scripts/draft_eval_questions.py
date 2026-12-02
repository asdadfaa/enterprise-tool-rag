"""第 3 周辅助工具：从已构建的 chunks.jsonl 中分层抽样，调用 DeepSeek 起草候选评测题初稿。

重要提醒（面试加分铁律）：
    本脚本生成的 `data/eval/candidates_draft.jsonl` 仅作为初稿！
    你必须逐条打开原 PDF 核对页码与数值，并亲自补充 15 道原文档中不存在依据的「近似诱导拒答题」，
    最终整理保存为 `data/eval/golden_100.jsonl`。

用法：
    uv run python scripts/draft_eval_questions.py --count 30
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openai import OpenAI
from src.config import settings
from src.schemas import DocumentChunk, EvalSample

DRAFT_PROMPT = """请严格基于下方提供的企业文档切片，设计 1 道高质量评测问答对，并仅输出合法 JSON：
- 若切片包含多个数值或表格，优先出 `"numerical_calc"`（需两步运算如差额、同比、报销总额）题型；
- 否则出 `"single_hop"` 事实题。
- 输出 JSON 字段必须严格匹配：
  {{"category": "single_hop 或 numerical_calc", "question": "...", "ground_truth": "...", "key_numbers": ["..."]}}

【切片元数据】文档：{doc_name}，页码：第 {page_num} 页，章节：{section_path}
【切片内容】
{text}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="辅助起草黄金评测集初稿")
    parser.add_argument("--count", type=int, default=20, help="本次抽样起草题目数量")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    chunks_file = settings.index_dir / "chunks.jsonl"
    if not chunks_file.exists():
        raise SystemExit(f"未找到 {chunks_file}，请先完成第 1 周建库（scripts/build_index.py）！")

    chunks = [
        DocumentChunk.model_validate_json(line)
        for line in chunks_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    random.seed(args.seed)
    sampled = random.sample(chunks, k=min(args.count, len(chunks)))

    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
    out_path = settings.eval_dir / "candidates_draft.jsonl"
    settings.ensure_dirs()

    generated = 0
    with out_path.open("w", encoding="utf-8") as fw:
        for idx, chunk in enumerate(sampled, start=1):
            resp = client.chat.completions.create(
                model=settings.deepseek_model,
                temperature=0.3,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "user",
                        "content": DRAFT_PROMPT.format(
                            doc_name=chunk.doc_name,
                            page_num=chunk.page_num,
                            section_path=chunk.section_path,
                            text=chunk.text,
                        ),
                    }
                ],
            )
            raw = json.loads(resp.choices[0].message.content or "{}")
            sample = EvalSample(
                qid=f"DRAFT_{idx:03d}",
                category=raw.get("category", "single_hop"),
                question=raw["question"],
                ground_truth=raw["ground_truth"],
                key_numbers=[str(x) for x in raw.get("key_numbers", [])],
                gold_sources=[{"doc_name": chunk.doc_name, "pages": [chunk.page_num]}],
                is_answerable=True,
            )
            fw.write(sample.model_dump_json() + "\n")
            generated += 1
            print(f"[{generated}/{len(sampled)}] 已起草: {sample.question}")

    print(f"\n初稿已保存至 {out_path}，请务必人工回查原 PDF 核验页码与标准答案后合入 golden_100.jsonl！")


if __name__ == "__main__":
    main()
