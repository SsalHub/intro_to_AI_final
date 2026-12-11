"""화면 계산 테스트 (단계 ⑦): 합계 행 · 충족 표 · 근거 원문 · 대체 차트가 데이터와 일치하는지."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent  # noqa: E402
import app  # noqa: E402
import data_loader as dl  # noqa: E402
from test_agent import FakeLLM, act  # noqa: E402

PLAN = [596, 606, 649, 1074]
SLOTS = {"밥": 1, "국&찌개": 1, "반찬": 2}
COND = {"max_sodium": 800, "min_protein": 25, "exclude_ingredients": ["새우"]}
CITE = {"doc_name": "recipe_steps.md", "location": "recipe_steps.md · 레시피 #649 · 6단계"}


def run(with_chart=False):
    steps = [act("search_docs", query="닭순대 찜통에서 찐다", recipe_ids=[649]),
             act("optimize_meal", slots=SLOTS, **COND),
             act("validate_plan", recipe_ids=PLAN, constraints=COND)]
    if with_chart:
        steps.append(act("draw_chart", combos=[PLAN], max_sodium=800))
    steps.append({"thought": "끝", "action": "final_answer", "action_input": {
        "recipe_ids": PLAN, "summary": "요약", "citations": [CITE, {"doc_name": "x", "location": "y"}],
        "unmet_or_unknown": ""}})
    return agent.run_agent("x", FakeLLM(steps))


def test_plan_table_totals_recomputed_from_data():
    df = dl.load_recipes()
    t = app.plan_table(PLAN)
    assert list(t["레시피"][:4]) == list(df.loc[PLAN, "name"])
    total = t.iloc[-1]
    assert total["레시피"] == "합계"
    assert total["단백질(g)"] == round(df.loc[PLAN, "protein"].sum(), 1)
    assert total["나트륨(mg)"] == round(df.loc[PLAN, "sodium"].sum(), 1)


def test_check_and_verify_tables():
    out = run()
    ct = app.check_table(out["validation"])
    assert set(ct["충족"]) == {"✅"} and "나트륨 합계" in set(ct["조건"])
    vt = app.verify_table(out["checks"])
    assert list(vt["결과"]) == ["❌", "✅", "✅"]   # 인용 하나(x · y)는 검색하지 않은 출처
    assert app.check_table(None).empty


def test_citation_rows_attach_searched_text():
    out = run()
    rows = app.citation_rows(out["final"], out["results"])
    assert rows[0]["위치"] == CITE["location"] and "찜통" in rows[0]["원문 일부"]
    assert rows[1]["원문 일부"] == "(이번 검색 결과에 없음)"


def test_fallback_chart_only_when_agent_drew_none():
    out = run(with_chart=False)
    chart = app.fallback_chart(out)
    assert chart["rows"][0]["recipe_ids"] == PLAN and chart["max_sodium"] == 800
    assert app.fallback_chart(run(with_chart=True)) is None


def test_step_header():
    out = run()
    assert app.step_header(out["steps"][0]).startswith("✅ 1단계 · search_docs · 실행 · 검색:")


def new_app():
    """화면 테스트용 AppTest. 실제 .streamlit/secrets.toml의 키를 절대 쓰지 않도록 빈 값으로 덮어쓴다
    (덮어쓰지 않으면 「실행」 단추 테스트가 실제 Gemini API를 부른다)."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.secrets["GEMINI_API_KEY"] = ""
    return at


def test_result_screen_renders_without_error():
    # API 키 없이 결과 화면을 확인: 가짜 LLM 실행 결과를 세션에 넣고 화면을 그린다
    at = new_app()
    at.session_state["last"] = run(with_chart=False)
    at.run()
    assert not at.exception
    texts = " ".join(m.value for m in at.markdown)
    for title in ("추천 조합", "제약조건 충족 여부", "근거", "조리 순서 요약", "하네스 근거 검증", "단계 기록"):
        assert title in texts
    assert len(at.dataframe) >= 4                       # 추천 조합 · 충족 · 근거 · 검증 표
    assert any("닭순대" in e.label for e in at.expander)  # 조리 순서 요약
    assert at.sidebar.metric[0].value == "1,156건"


def test_missing_key_message_and_run_not_counted():
    at = new_app()
    at.run()
    at.text_area[0].input("나트륨 800mg 이하 한 끼").run()
    next(b for b in at.button if b.label == "실행").click().run()
    assert any("GEMINI_API_KEY" in e.value for e in at.error)
    assert at.session_state["runs_used"] == 0


def test_model_comes_from_secrets():
    import agent

    at = new_app()
    at.run()
    assert any(c.value == f"모델: {agent.DEFAULT_MODEL} (기본값)" for c in at.sidebar.caption)
    at = new_app()
    at.secrets["GEMINI_MODEL"] = "gemini-test-model"
    at.run()
    assert any(c.value == "모델: gemini-test-model" for c in at.sidebar.caption)


def test_quota_exceeded_result_shows_friendly_message():
    at = new_app()
    at.session_state["last"] = {"status": "한도 초과", "final": None, "steps": [], "results": {}, "charts": [],
                                "checks": [], "validation": None, "warnings": [], "messages": [],
                                "error": "Gemini API 무료 사용 한도를 다 썼습니다 (하루 20회). 약 1시간 8분 뒤에 다시 시도하세요."}
    at.run()
    assert not at.exception
    assert any("무료 사용 한도" in e.value for e in at.error)
