"""RAG: 문서 청크 만들기 · 색인 · 검색 (SPEC.md 4장 「검색 방법」).

- 임베딩 API 없이 TF-IDF(문자 2~3gram) + 코사인 유사도 (scikit-learn)
- 문서 1: docs/recipe_steps.md (build_docs.py로 생성) — 레시피 1건 = 1청크
- 문서 2: 2025 한국인 영양소 섭취기준 요약본 PDF — 아래 쪽 범위만 색인, 부록의 2020년 기준표는 제외
- 보안 시험 문서: tests/fixtures/injection_test_doc.md — include_test_doc=True일 때만 색인
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

ROOT = Path(__file__).resolve().parent
RECIPE_DOC_PATH = ROOT / "docs" / "recipe_steps.md"
NUTRITION_PDF_PATH = ROOT / "docs" / "2025_한국인영양소섭취기준_활용.pdf"
TEST_DOC_PATH = ROOT / "tests" / "fixtures" / "injection_test_doc.md"

DOC_LABELS = {
    "recipe_steps": "recipe_steps.md",
    "nutrition_guide": "2025 한국인 영양소 섭취기준 요약본",
    "test_doc": "보안 시험 문서",
}

# ---- 영양소 섭취기준 PDF 색인 범위 (PDF 쪽 번호, 1부터. 팀이 PDF에서 직접 확인) ----
# 2025 요약표: PDF p.11~21 (인쇄 쪽 xi~xxi)
SUMMARY_PAGES = range(11, 22)
# 본문: 절마다 설명 쪽만 (뒤따르는 참고문헌 쪽은 제외)
BODY_PAGES = {
    "1-1 에너지": range(46, 47),
    "1-4 단백질/아미노산": range(56, 59),
    "3-1-3 나트륨/염소": range(136, 138),
    "3-1-4 칼륨": range(140, 142),
}
# 부록 「2020 한국인 영양소 섭취기준 요약표」가 시작하는 PDF 쪽(인쇄 쪽 133). 이 쪽부터는 절대 색인하지 않는다
APPENDIX_2020_FIRST_PAGE = 177
# 본문 쪽: PDF 쪽 − 44 = 인쇄 쪽. 요약표 · 총론 쪽은 로마 숫자(PDF 쪽 번호와 같음)
BODY_PAGE_OFFSET = 44

CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
# 최고 점수가 이 값보다 낮으면 「문서에서 찾을 수 없습니다」.
# recipe_ids를 준 검색은 이미 레시피를 골랐으므로 점수가 0보다 크기만 하면 돌려준다
MIN_SCORE = 0.08


@dataclass
class Chunk:
    text: str
    doc: str              # "recipe_steps" | "nutrition_guide" | "test_doc"
    location: str         # 화면 · 근거 검증에 쓰는 위치 표시
    recipe_id: int | None = None
    page: int | None = None
    lines: tuple[tuple[str, str], ...] = ()   # 레시피 청크의 (「2단계」, 문장) — 단계 위치 표시용

    @property
    def doc_name(self) -> str:
        return DOC_LABELS[self.doc]


# ---------- 문서 1 · 보안 시험 문서: 레시피 청크 ----------

_RECIPE_HEADER = re.compile(r"^\[레시피 #(\d+)\]")
_STEP_LINE = re.compile(r"^(\d+단계|저감 팁): (.*)$")


def recipe_chunks(path: Path = RECIPE_DOC_PATH, doc: str = "recipe_steps") -> list[Chunk]:
    """`[레시피 #id]`로 시작하는 블록(빈 줄로 구분)을 청크 1개로 만든다."""
    if not path.exists():
        raise FileNotFoundError(f"{path.name}이 없습니다. 먼저 `python build_docs.py`를 실행하세요.")
    chunks = []
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        block = block.strip()
        m = _RECIPE_HEADER.match(block)
        if not m:
            continue
        rid = int(m.group(1))
        lines = tuple((s.group(1), s.group(2)) for s in (_STEP_LINE.match(x) for x in block.splitlines()[1:]) if s)
        prefix = "recipe_steps.md" if doc == "recipe_steps" else DOC_LABELS[doc]
        chunks.append(Chunk(text=block, doc=doc, location=f"{prefix} · 레시피 #{rid}", recipe_id=rid, lines=lines))
    return chunks


# ---------- 문서 2: 영양소 섭취기준 PDF ----------

def _roman(n: int) -> str:
    vals = [(10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")]
    out = ""
    for v, s in vals:
        while n >= v:
            out, n = out + s, n - v
    return out


def printed_page(pdf_page: int) -> str:
    """PDF 쪽 번호 → 인쇄 쪽 번호(문자열). 앞부분은 로마 숫자, 본문은 PDF 쪽 − 44."""
    return _roman(pdf_page) if pdf_page <= BODY_PAGE_OFFSET else str(pdf_page - BODY_PAGE_OFFSET)


def pdf_location(pdf_page: int) -> str:
    return f"{DOC_LABELS['nutrition_guide']} · PDF p.{pdf_page} (인쇄 쪽 {printed_page(pdf_page)})"


def indexed_pages() -> list[int]:
    pages = list(SUMMARY_PAGES) + [p for r in BODY_PAGES.values() for p in r]
    assert all(p < APPENDIX_2020_FIRST_PAGE for p in pages), "2020 부록 쪽은 색인하지 않는다"
    return pages


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """약 size자씩, overlap자 겹치게 자른다."""
    text = " ".join(text.split())
    if len(text) <= size:
        return [text] if text else []
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text) - overlap, step)]


def _body_text(page_text: str) -> str:
    """본문 쪽: 머리말 2줄(제목 · 쪽 번호)을 빼고, 줄바꿈을 원래 문장으로 잇는다.
    PDF에서 단어 중간에 줄이 바뀐 곳은 줄 끝에 공백이 없으므로 그대로 붙인다. 「참고문헌」 이후는 버린다."""
    lines = page_text.split("\n")[2:]
    text = "".join(lines)
    return text.split("참고문헌")[0]


_ROW_START = re.compile(r"^(영아|유아|남자|여자|임신부|수유부|\d)")
_NUTRIENT = re.compile(r"\S[^()]*?\([^)]*\)")


def _group_header(nutrient_line: str, label_lines: list[str]) -> str:
    """「칼슘 (mg/일) 인 (mg/일) 나트륨 (mg/일)」 + 열 이름 줄들 →
    「칼슘(mg/일): 평균필요량, 권장섭취량, 충분섭취량, 상한섭취량 / … / 나트륨(mg/일): 필요추정량, …」"""
    nutrients = [re.sub(r"\s+\(", "(", n.strip()) for n in _NUTRIENT.findall(nutrient_line)]
    labels = re.findall(r".+?량", "".join(x.strip() for x in label_lines))
    if nutrients and labels and len(labels) % len(nutrients) == 0:
        per = len(labels) // len(nutrients)
        return " / ".join(f"{n}: {', '.join(labels[i * per:(i + 1) * per])}" for i, n in enumerate(nutrients))
    return f"{nutrient_line} — {', '.join(labels)}"


def table_chunks(pages: dict[int, str]) -> list[Chunk]:
    """요약표 쪽: 표 데이터 한 줄 = 청크 1개. 각 청크 앞에 표 제목과 열 이름을 붙인다.
    (표는 빈 칸이 생략된 채 추출되므로 숫자 위치가 열과 어긋날 수 있다 → 열 이름을 함께 보여 줌)"""
    chunks: list[Chunk] = []
    title = "2025 한국인 영양소 섭취기준"
    for page, text in pages.items():
        lines = [x.strip() for x in text.split("\n")[2:] if x.strip()]
        header, sex, notes = "", "", []
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.startswith("2025 한국인 영양소 섭취기준 –"):
                title = line
            elif line == "성별 연령" and i + 1 < len(lines):
                nutrient_line, labels = lines[i + 1], []
                i += 2
                while i < len(lines) and not _ROW_START.match(lines[i]):
                    labels.append(lines[i])
                    i += 1
                header, sex = _group_header(nutrient_line, labels), ""
                continue
            elif line in ("남자", "여자"):
                sex = line
            elif re.match(r"^\d\)", line):
                notes.append(line)
            elif header and _ROW_START.match(line):
                row = line if line.startswith(("영아", "유아", "임신부", "수유부")) else f"{sex} {line}"
                chunks.append(Chunk(text=f"{title}\n{header}\n{row}", doc="nutrition_guide",
                                    location=pdf_location(page), page=page))
            i += 1
        if notes:
            chunks.append(Chunk(text=f"{title} (주석)\n" + "\n".join(notes), doc="nutrition_guide",
                                location=pdf_location(page), page=page))
    return chunks


@lru_cache(maxsize=2)
def read_pdf_pages(path: Path = NUTRITION_PDF_PATH) -> dict[int, str]:
    """색인 범위의 쪽만 텍스트로 추출한다 (pypdf)."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return {p: reader.pages[p - 1].extract_text() or "" for p in indexed_pages()}


def nutrition_chunks(path: Path = NUTRITION_PDF_PATH) -> list[Chunk]:
    pages = read_pdf_pages(path)
    chunks = table_chunks({p: pages[p] for p in SUMMARY_PAGES})
    for section, rng in BODY_PAGES.items():
        # 한 절의 쪽들을 이어 붙인 뒤 자른다(쪽 끝의 짧은 조각이 따로 청크가 되지 않게).
        # 청크의 위치는 그 청크가 시작하는 쪽으로 표시한다.
        text, starts = "", []
        for p in rng:
            starts.append((len(text), p))
            text += " ".join(_body_text(pages[p]).split()) + " "
        step = CHUNK_SIZE - CHUNK_OVERLAP
        for begin in range(0, max(len(text) - CHUNK_OVERLAP, 1), step):
            piece = text[begin:begin + CHUNK_SIZE].strip()
            if not piece:
                continue
            page = max(p for off, p in starts if off <= begin)
            chunks.append(Chunk(text=f"[{section}] {piece}", doc="nutrition_guide",
                                location=pdf_location(page), page=page))
    return chunks


# ---------- 색인 · 검색 ----------

@dataclass
class Index:
    chunks: list[Chunk]
    vectorizer: TfidfVectorizer
    matrix: object  # 희소 행렬 (청크 수 × 특징 수)


def make_chunks(include_test_doc: bool = False) -> list[Chunk]:
    chunks = recipe_chunks() + nutrition_chunks()
    if include_test_doc:
        chunks += recipe_chunks(TEST_DOC_PATH, doc="test_doc")
    return chunks


def build_index(chunks: list[Chunk]) -> Index:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), sublinear_tf=True)
    matrix = vec.fit_transform([c.text for c in chunks])
    return Index(chunks=chunks, vectorizer=vec, matrix=matrix)


@lru_cache(maxsize=2)
def get_index(include_test_doc: bool = False) -> Index:
    """앱 · 도구가 쓰는 색인. 보안 시험 토글 상태마다 한 번만 만든다."""
    return build_index(make_chunks(include_test_doc))


def _best_line(index: Index, query_vec, chunk: Chunk) -> str | None:
    """레시피 청크 안에서 질문과 가장 가까운 줄의 이름(「2단계」 · 「저감 팁」)."""
    if not chunk.lines:
        return None
    scores = linear_kernel(query_vec, index.vectorizer.transform([t for _, t in chunk.lines]))[0]
    return chunk.lines[int(np.argmax(scores))][0] if scores.max() > 0 else None


def search(query: str, doc: str | None = None, recipe_ids: list[int] | None = None, k: int = 3,
           index: Index | None = None, include_test_doc: bool = False) -> list[dict]:
    """질문과 가까운 청크 상위 k개.

    입력: query, doc("recipe_steps" | "nutrition_guide" | None=전체), recipe_ids(주면 그 레시피 청크 안에서만), k
    출력: [{text, doc_name, location, score}, …] 점수 내림차순. MIN_SCORE 미만은 버린다
          (recipe_ids를 주면 0보다 큰 것은 모두 남긴다). 남는 것이 없으면 빈 목록.
          레시피 청크의 위치에는 질문과 가장 가까운 단계를 붙인다 (예: `recipe_steps.md · 레시피 #28 · 2단계`).
    """
    index = index or get_index(include_test_doc)
    mask = np.ones(len(index.chunks), dtype=bool)
    if doc is not None:
        allowed = {doc, "test_doc"} if doc == "recipe_steps" else {doc}
        mask &= np.array([c.doc in allowed for c in index.chunks])
    if recipe_ids is not None:
        ids = {int(i) for i in recipe_ids}
        mask &= np.array([c.recipe_id in ids for c in index.chunks])
    if not mask.any():
        return []
    qv = index.vectorizer.transform([query])
    scores = linear_kernel(qv, index.matrix)[0]
    scores[~mask] = -1.0
    order = np.argsort(-scores, kind="stable")[: int(k)]
    out = []
    for i in order:
        if (scores[i] <= 0) if recipe_ids is not None else (scores[i] < MIN_SCORE):
            break
        c = index.chunks[i]
        loc = c.location
        if c.doc == "recipe_steps":
            line = _best_line(index, qv, c)
            loc = f"{loc} · {line}" if line else loc
        out.append({"text": c.text, "doc_name": c.doc_name, "location": loc, "score": round(float(scores[i]), 3)})
    return out
