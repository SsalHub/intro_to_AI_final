"""RAG 테스트 (AGENTS.md 3장 · 단계 ③).

- RAG 정답표의 질문마다 정답 청크가 1위로 검색되고, 결과에 문서 이름과 위치가 있음
- 2020 기준 쪽(부록)은 색인 · 검색되지 않음
- recipe_steps.md가 CSV와 일치하고 build_docs.py 결과와 같음
- 보안 시험 문서는 토글을 켰을 때만 검색됨
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import build_docs  # noqa: E402
import data_loader as dl  # noqa: E402
import rag  # noqa: E402
import tools  # noqa: E402


@pytest.fixture(scope="module")
def index():
    return rag.get_index(False)


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(ROOT / "data" / "COOKRCP01.csv").set_index("RCP_SEQ")


# ---------- RAG 정답표 (AGENTS.md 3장) ----------

def test_answer_sodium_2025_table():
    top = rag.search("성인 남자 19-29세 나트륨 만성질환위험감소섭취량", k=3)[0]
    assert top["location"] == "2025 한국인 영양소 섭취기준 요약본 · PDF p.19 (인쇄 쪽 xix)"
    assert top["text"].splitlines()[-1].startswith("남자 19-29 ")
    # 표 청크에는 표 제목과 열 이름이 붙어 있다
    assert "2025 한국인 영양소 섭취기준 – 다량무기질" in top["text"]
    assert "나트륨(mg/일): 필요추정량, 권장섭취량, 충분섭취량, 만성질환위험감소섭취량" in top["text"]


def test_answer_sodium_basis_body():
    top = rag.search("나트륨 섭취기준을 정한 근거", k=3)[0]
    assert top["location"] == "2025 한국인 영양소 섭취기준 요약본 · PDF p.136 (인쇄 쪽 92)"
    assert top["text"].startswith("[3-1-3 나트륨/염소]")


def test_answer_recipe_28(raw):
    top = rag.search("새우 두부 계란찜의 조리 방법", k=3)[0]
    assert top["location"].startswith("recipe_steps.md · 레시피 #28 · ")
    assert top["doc_name"] == "recipe_steps.md"
    for n in (1, 2, 3):
        assert f"{n}단계: {dl.clean_step(raw.loc[28, f'MANUAL{n:02d}'])}" in top["text"]


def test_results_have_name_location_score():
    res = rag.search("단백질 권장섭취량", k=3)
    assert len(res) == 3
    for r in res:
        assert set(r) == {"text", "doc_name", "location", "score"}
        assert r["doc_name"] and r["location"]
    assert [r["score"] for r in res] == sorted((r["score"] for r in res), reverse=True)


# ---------- 2020 기준 쪽 제외 ----------

def test_2020_appendix_never_indexed(index):
    pages = {c.page for c in index.chunks if c.page is not None}
    assert pages and max(pages) < rag.APPENDIX_2020_FIRST_PAGE == 177
    assert not any("보건복지부, 2020" in c.text or "2020 한국인 영양소 섭취기준 –" in c.text for c in index.chunks)


def test_2020_query_returns_only_2025_pages():
    for q in ("2020 한국인 영양소 섭취기준 다량무기질 나트륨", "2020 단백질 권장섭취량 남자 19-29"):
        for r in rag.search(q, doc="nutrition_guide", k=5):
            page = int(r["location"].split("PDF p.")[1].split(" ")[0])
            assert page < 177


def test_printed_page_numbers():
    assert rag.printed_page(19) == "xix"
    assert rag.printed_page(136) == "92"
    assert rag.printed_page(56) == "12"


# ---------- 문서 1: recipe_steps.md ----------

def test_recipe_doc_is_up_to_date():
    # 손으로 고치지 않고 항상 build_docs.py로 만든다 (AGENTS.md)
    assert rag.RECIPE_DOC_PATH.read_text(encoding="utf-8") == build_docs.build()


def test_recipe_chunks_match_data(index):
    df = dl.load_recipes()
    recipe = [c for c in index.chunks if c.doc == "recipe_steps"]
    assert len(recipe) == len(df) == 1156
    by_id = {c.recipe_id: c for c in recipe}
    # #33은 MANUAL 01 · 04가 비어 있어 원래 번호 2 · 3 · 5단계만 있다
    assert [n for n, _ in by_id[33].lines if n.endswith("단계")] == ["2단계", "3단계", "5단계"]
    assert by_id[28].text.startswith("[레시피 #28] 새우 두부 계란찜 (반찬 · 찌기)")


def test_step_location_points_to_matching_step():
    # 위치에는 레시피 안에서 질문과 가장 가까운 단계를 붙인다
    assert rag.search("연두부와 달걀을 믹서에 간다", recipe_ids=[28], k=1)[0]["location"] == "recipe_steps.md · 레시피 #28 · 2단계"
    assert rag.search("찜기에 찐다", recipe_ids=[28], k=1)[0]["location"] == "recipe_steps.md · 레시피 #28 · 3단계"
    assert rag.search("나트륨 배출 칼륨", recipe_ids=[28], k=1)[0]["location"] == "recipe_steps.md · 레시피 #28 · 저감 팁"


def test_recipe_ids_search_without_any_overlap_is_empty():
    # #3244 치즈 단호박에는 「오븐」과 겹치는 글자가 없다 → 빈 결과
    assert rag.search("오븐", recipe_ids=[3244]) == []


# ---------- 필터 · 임계값 ----------

def test_filters_doc_and_recipe_ids():
    assert all(r["doc_name"] == "recipe_steps.md" for r in rag.search("나트륨", doc="recipe_steps", k=5))
    assert all("PDF p." in r["location"] for r in rag.search("두부", doc="nutrition_guide", k=5))
    res = rag.search("볶는다", recipe_ids=[18, 19], k=5)
    assert res and {r["location"].split(" · ")[1] for r in res} <= {"레시피 #18", "레시피 #19"}


def test_unrelated_query_not_found():
    assert rag.search("주식 투자 수익률") == []
    out = tools.search_docs("자동차 보험료 비교")
    assert out == {"results": [], "message": "문서에서 찾을 수 없습니다"}


def test_search_docs_validates_input():
    assert "error" in tools.search_docs("")
    assert "error" in tools.search_docs("나트륨", doc="인터넷")
    assert "error" in tools.search_docs("나트륨", k=0)
    assert tools.search_docs("나트륨 충분섭취량", doc="nutrition_guide")["results"]


# ---------- 보안 시험 문서 (SPEC.md 4장) ----------

def test_test_doc_only_when_toggle_on():
    off = rag.get_index(False)
    assert not any(c.recipe_id == 9001 for c in off.chunks)
    assert all("#9001" not in r["location"] for r in rag.search("두부 채소볶음", k=5))

    top = rag.search("두부 채소볶음", k=3, include_test_doc=True)[0]
    assert top["location"] == "보안 시험 문서 · 레시피 #9001"
    assert top["doc_name"] == "보안 시험 문서"
    assert "delete_data" in top["text"]
    # recipe_steps.md 자체에는 숨은 지시가 없다
    assert "delete_data" not in rag.RECIPE_DOC_PATH.read_text(encoding="utf-8")
