"""CSV → docs/recipe_steps.md (RAG 문서 1, SPEC.md 4장).

이 파일은 손으로 고치지 않고 항상 이 스크립트로 다시 만든다 (AGENTS.md 「RAG 문서」).
실행: python build_docs.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import data_loader as dl

OUT_PATH = Path(__file__).resolve().parent / "docs" / "recipe_steps.md"
HEADER = "# 레시피 조리 순서\n\n식품의약품안전처 조리식품 레시피 DB(COOKRCP01)에서 `build_docs.py`로 생성. 직접 고치지 않는다.\n"


def recipe_block(row: pd.Series) -> str:
    """레시피 1건을 청크 1개 형식의 문자열로 만든다.

    [레시피 #28] 새우 두부 계란찜 (반찬 · 찌기)
    1단계: 손질된 새우를 끓는 물에 데쳐 건진다.
    저감 팁: ...
    단계 번호는 원본 MANUAL 번호를 그대로 쓴다 (빈 칸을 건너뛰어도 번호를 당기지 않음).
    """
    lines = [f"[레시피 #{int(row['id'])}] {row['name']} ({row['category']} · {row['method']})"]
    lines += [f"{n}단계: {text}" for n, text in row["steps"]]
    tip = " ".join(str(row["na_tip"]).split())
    if tip:
        lines.append(f"저감 팁: {tip}")
    return "\n".join(lines)


def build(df: pd.DataFrame | None = None) -> str:
    """전체 레시피(이상치 포함)를 id 순으로 이어 붙인 문서 문자열."""
    df = dl.load_recipes() if df is None else df
    blocks = [recipe_block(row) for _, row in df.sort_index().iterrows()]
    return HEADER + "\n" + "\n\n".join(blocks) + "\n"


def main() -> None:
    text = build()
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(text, encoding="utf-8")
    print(f"{OUT_PATH.name}: 레시피 {text.count('[레시피 #')}건, {len(text):,}자")


if __name__ == "__main__":
    main()
