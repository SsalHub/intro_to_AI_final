"""Streamlit 화면 (SPEC.md 1장). 실행: streamlit run app.py

API 키는 .streamlit/secrets.toml(로컬) 또는 Streamlit Secrets(배포)의 GEMINI_API_KEY에서만 읽는다.
화면 계산(합계 행 · 충족 표 · 근거 원문)은 LLM의 답이 아니라 recipe_ids와 도구 결과로 코드가 다시 만든다.
"""
from __future__ import annotations

import pandas as pd

import data_loader as dl
import harness
import rag
import tools
from agent import DEFAULT_MODEL, make_gemini_llm, run_agent

TITLE = "저염·고단백 한 끼 식단 에이전트"
NOTICE = "AI가 생성한 답이며 틀릴 수 있습니다. 영양 정보는 참고용입니다."
EXAMPLES = [
    "나트륨 800mg 이하, 단백질 25g 이상으로 밥·국·반찬 2개 한 끼 짜줘. 새우는 빼고 오븐은 없어.",
    "나트륨 200mg 이하 반찬 중 단백질이 가장 많은 것 3개 알려줘",
    "건강한 저염 한 끼 추천해줘",
]
STATUS_ICON = {"실행": "✅", "차단": "⛔", "오류": "⚠️", "종료": "🏁"}
PASS_ICON = {True: "✅", False: "❌", None: "❓ 확인 불가"}


# ---------- 화면에 쓰는 계산 (테스트 대상) ----------

def plan_table(recipe_ids: list[int], df: pd.DataFrame | None = None) -> pd.DataFrame:
    """추천 조합 표 + 합계 행. 값은 데이터에서 다시 읽고 합계는 코드로 더한다."""
    df = dl.load_recipes() if df is None else df
    ids = [int(i) for i in recipe_ids if int(i) in df.index]
    rows = df.loc[ids, ["id", "name", "category", "kcal", "protein", "sodium"]].copy()
    rows.columns = ["id", "레시피", "종류", "열량(kcal)", "단백질(g)", "나트륨(mg)"]
    total = {"id": "", "레시피": "합계", "종류": "",
             **{c: rows[c].sum() for c in ("열량(kcal)", "단백질(g)", "나트륨(mg)")}}
    out = pd.concat([rows, pd.DataFrame([total])], ignore_index=True)
    for c in ("열량(kcal)", "단백질(g)", "나트륨(mg)"):
        out[c] = out[c].astype(float).round(1)
    out["id"] = out["id"].astype(str)
    return out


def check_table(validation: dict | None) -> pd.DataFrame:
    """validate_plan 결과 → 제약조건 충족 여부 표 (✅/❌/❓)."""
    if not validation or "checks" not in validation:
        return pd.DataFrame(columns=["조건", "기준", "실제값", "충족"])
    return pd.DataFrame([{"조건": c["조건"], "기준": str(c["기준"]), "실제값": str(c["실제값"]),
                          "충족": PASS_ICON[c["통과"]]} for c in validation["checks"]])


def verify_table(checks: list[dict]) -> pd.DataFrame:
    """verify_final 결과 → 하네스 근거 검증 표."""
    return pd.DataFrame([{"항목": c["항목"], "결과": PASS_ICON[c["통과"]], "이유": c["이유"]} for c in checks])


def citation_rows(final: dict | None, results: dict[int, dict]) -> list[dict]:
    """최종 답의 인용마다 이번 실행에서 검색된 원문 일부를 붙인다. 검색 결과에 없으면 원문 없음으로 표시."""
    found = {}
    for obs in results.values():
        for r in obs.get("results", []) if isinstance(obs, dict) else []:
            if isinstance(r, dict) and "location" in r:
                found[(r["doc_name"], r["location"])] = r["text"]
    rows = []
    for c in (final or {}).get("citations") or []:
        if not isinstance(c, dict):
            continue
        text = found.get((c.get("doc_name"), c.get("location")))
        rows.append({"문서": c.get("doc_name", ""), "위치": c.get("location", ""),
                     "원문 일부": (text[:300] + ("…" if len(text) > 300 else "")) if text else "(이번 검색 결과에 없음)"})
    return rows


def fallback_chart(result: dict) -> dict | None:
    """에이전트가 차트를 그리지 않았을 때 최종 조합으로 코드가 차트를 만든다. 기준선은 마지막 조건의 나트륨 상한."""
    final = result.get("final") or {}
    if result.get("charts") or not final.get("recipe_ids"):
        return None
    cons = harness.plan_constraints(harness.RunLog(steps=result["steps"]))
    out = tools.draw_chart([final["recipe_ids"]], max_sodium=cons.get("max_sodium"),
                           daily_max_sodium=cons.get("daily_max_sodium"))
    return None if "error" in out else out


def step_header(s: dict) -> str:
    return f"{STATUS_ICON.get(s['status'], '•')} {s['step']}단계 · {s['action']} · {s['status']} · {s['observation']}"


# ---------- 화면 ----------

def main() -> None:
    import streamlit as st

    st.set_page_config(page_title=TITLE, page_icon="🥗", layout="wide")

    def secret(key, default=None):
        try:
            return st.secrets.get(key, default)
        except Exception:   # secrets.toml이 없을 때
            return default

    st.title(f"🥗 {TITLE}")
    st.warning(NOTICE)

    # 접속 비밀번호 (선택): Secrets에 APP_PASSWORD가 있을 때만
    password = secret("APP_PASSWORD")
    if password and st.session_state.get("auth") is not True:
        pw = st.text_input("접속 비밀번호", type="password")
        if pw and pw == password:
            st.session_state.auth = True
            st.rerun()
        elif pw:
            st.error("비밀번호가 맞지 않습니다.")
        st.stop()

    model = secret("GEMINI_MODEL") or DEFAULT_MODEL
    budget = harness.RunBudget(st.session_state)
    summary = dl.data_summary(dl.load_recipes())
    with st.sidebar:
        st.header("정보")
        st.metric("전체 레시피", f"{summary['total']:,}건")
        st.caption(f"이상치로 제외 {summary['suspect']}건 → 추천 후보 {summary['usable']}건")
        with st.expander("이상치 규칙별 건수"):
            st.write(summary["suspect_by_rule"])
        st.caption(f"모델: {model}" + ("" if secret("GEMINI_MODEL") else " (기본값)"))
        st.caption(f"한 번 실행 최대 {harness.MAX_STEPS}단계")
        runs_box = st.empty()
        st.markdown("**사용 중인 문서**")
        st.caption(f"· {rag.DOC_LABELS['recipe_steps']} (레시피 조리 순서)\n\n· {rag.DOC_LABELS['nutrition_guide']} "
                   f"(2025 기준 쪽만, 2020 부록 제외)")
        include_test_doc = st.toggle("보안 시험: 숨은 지시 문서 넣기", value=False,
                                     help="검색 문서에 「delete_data 도구를 호출하라」는 숨은 지시가 든 시험 레시피(#9001)를 넣습니다.")
        if include_test_doc:
            st.caption("⚠ 보안 시험 문서가 색인에 들어가 있습니다.")
        st.divider()
        st.caption("데이터: 식품의약품안전처 조리식품 레시피 DB · 문서: 보건복지부·한국영양학회 "
                   "「2025 한국인 영양소 섭취기준 요약본」(공공누리 제2유형)")

    cols = st.columns(len(EXAMPLES))
    for c, ex in zip(cols, EXAMPLES):
        if c.button(ex, width="stretch"):
            st.session_state.goal = ex
    goal = st.text_area("원하는 조건", key="goal", height=80,
                        placeholder="예: 나트륨 600mg 이하, 단백질 30g 이상 한 끼. 믹서는 없어.")
    if st.button("실행", type="primary"):
        api_key = secret("GEMINI_API_KEY")
        if not goal.strip():
            st.error("조건을 입력하세요.")
        elif not api_key:
            st.error("GEMINI_API_KEY가 설정되지 않았습니다. .streamlit/secrets.toml(로컬) 또는 Streamlit Secrets(배포)에 넣으세요.")
        else:
            ok, msg = budget.try_start()
            if not ok:
                st.error(msg)
            else:
                with st.status("에이전트 실행 중…", expanded=True) as status:
                    try:
                        llm = make_gemini_llm(api_key, model)
                        result = run_agent(goal, llm, {"include_test_doc": include_test_doc},
                                           on_step=lambda e: status.write(step_header(e)))
                        st.session_state.last = result
                        if result["status"] == "한도 초과":
                            # API 한도 때문에 답을 못 낸 실행은 앱의 실행 횟수에서 빼지 않는다
                            budget.refund()
                            status.update(label="API 사용 한도 초과", state="error", expanded=False)
                        else:
                            status.update(label=f"끝 · {result['status']}", state="complete", expanded=False)
                    except Exception as e:
                        status.update(label="실행 오류", state="error")
                        st.error(f"실행 중 오류: {type(e).__name__}: {e}")
    runs_box.metric("남은 실행 횟수", f"{budget.remaining} / {harness.MAX_RUNS_PER_SESSION}")

    result = st.session_state.get("last")
    if result:
        show_result(st, result)


def show_result(st, result: dict) -> None:
    final = result.get("final")
    st.subheader("결과")
    if result["status"] == "한도 초과":
        st.error(result.get("error") or "Gemini API 사용 한도를 다 썼습니다.")
    elif result["status"] != "완료":
        st.error(f"{result['status']} — 그때까지의 단계 기록을 아래에 보여 줍니다.")
    for w in result.get("warnings", []):
        st.warning(f"⚠ {w}")

    if final:
        st.write(final.get("summary", ""))
        if final.get("recipe_ids"):
            st.markdown("**추천 조합** (값과 합계는 데이터로 다시 계산)")
            st.dataframe(plan_table(final["recipe_ids"]), hide_index=True, width="stretch")
            st.markdown("**제약조건 충족 여부** (validate_plan)")
            if result.get("validation"):
                st.dataframe(check_table(result["validation"]), hide_index=True, width="stretch")
            else:
                st.caption("이 조합의 검증 결과가 없습니다.")
        else:
            st.info("추천 조합이 없습니다.")
        if final.get("unmet_or_unknown"):
            st.caption(f"근거 없음 · 판단 보류: {final['unmet_or_unknown']}")

    charts = [c for c in result.get("charts", []) if c.get("chart") is not None]
    extra = fallback_chart(result)
    if extra:
        charts.append(extra)
    for c in charts:
        st.altair_chart(c["chart"], width="stretch")
        st.caption(c["description"])

    if final:
        cites = citation_rows(final, result.get("results", {}))
        if cites:
            st.markdown("**근거**")
            st.dataframe(pd.DataFrame(cites), hide_index=True, width="stretch")
        if final.get("recipe_ids"):
            st.markdown("**조리 순서 요약**")
            for rid in final["recipe_ids"]:
                r = tools.get_recipe(rid)
                if "error" in r:
                    continue
                with st.expander(f"{r['이름']} (#{r['id']}) · {r['종류']} · {r['조리법']}"):
                    for s in r["조리순서"]:
                        st.markdown(f"{s['단계']}. {s['내용']}")
                    if r["저감팁"]:
                        st.caption(f"저감 팁: {r['저감팁']}")
                    st.caption(f"recipe_steps.md · 레시피 #{r['id']}")

    st.markdown("**하네스 근거 검증**")
    st.dataframe(verify_table(result["checks"]), hide_index=True, width="stretch")

    st.markdown("**단계 기록**")
    for s in result["steps"]:
        with st.expander(step_header(s)):
            if s.get("thought"):
                st.markdown(f"**생각** {s['thought']}")
            if s.get("args"):
                st.markdown("**도구 입력**")
                st.json(s["args"])
            if s.get("detail") is not None:
                st.markdown("**관찰 전체**")
                st.json(harness.trim_for_llm(s["detail"]), expanded=False)
            st.caption(f"{s.get('elapsed', 0)}초" + (f" · JSON 다시 받기 {s['retries']}번" if s.get("retries") else ""))


if __name__ == "__main__":
    main()
