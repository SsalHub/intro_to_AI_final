"""두뇌와 반복 과정 (SPEC.md 0 · 3장, AGENTS.md 단계 ⑤).

run_agent: 생각 → 행동(도구 실행) → 관찰을 반복하다가 final_answer가 나오거나 단계 한도에 닿으면 멈춘다.
LLM은 `llm(messages) -> str` 함수 하나로 받는다. 실제 앱은 make_gemini_llm, 테스트는 가짜 LLM을 넘긴다.
"""
from __future__ import annotations

import json
import time
from typing import Callable

import harness
import tools
from prompts import SYSTEM_PROMPT, user_message

LLM = Callable[[list[dict]], str]

# secrets.toml의 GEMINI_MODEL이 없을 때 쓰는 모델 (gemini-2.5-flash는 지원 종료 안내를 받아 교체)
DEFAULT_MODEL = "gemini-3.5-flash"
TEMPERATURE = 0.1

TOOL_FUNCTIONS: dict[str, Callable[..., dict]] = {
    "search_docs": tools.search_docs,
    "filter_recipes": tools.filter_recipes,
    "optimize_meal": tools.optimize_meal,
    "validate_plan": tools.validate_plan,
    "draw_chart": tools.draw_chart,
    "get_recipe": tools.get_recipe,
}
# LLM이 정하면 안 되는 인자: 앱 설정에서만 넣는다
APP_ONLY_ARGS = {"search_docs": ("include_test_doc",)}
TEST_ARGS = ("df", "index")


# ---------- LLM 연결 ----------

def to_gemini_contents(messages: list[dict]) -> list[dict]:
    """[{"role": "user"|"assistant", "content": str}] → Gemini contents 형식 (assistant → model)."""
    return [{"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages]


def make_gemini_llm(api_key: str, model: str = DEFAULT_MODEL, temperature: float = TEMPERATURE) -> LLM:
    """Gemini API를 부르는 llm 함수를 만든다. API 키는 호출하는 쪽(app.py)이 st.secrets에서 읽어 넘긴다."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=temperature,
                                         response_mime_type="application/json")

    def call(messages: list[dict]) -> str:
        resp = client.models.generate_content(model=model, contents=to_gemini_contents(messages), config=config)
        return resp.text or ""

    return call


# ---------- 도구 실행 ----------

def run_tool(action: str, args: dict, settings: dict) -> dict:
    """도구 하나를 실행한다. 앱 전용 인자는 LLM 값 대신 설정값으로 바꾸고, 예외는 {"error"}로 돌려준다."""
    args = {k: v for k, v in args.items() if k not in TEST_ARGS and k not in APP_ONLY_ARGS.get(action, ())}
    if action == "search_docs":
        args["include_test_doc"] = bool(settings.get("include_test_doc", False))
    try:
        out = TOOL_FUNCTIONS[action](**args)
    except TypeError as e:   # 없는 인자 이름 · 필수 인자 누락
        return {"error": f"도구 입력 오류: {e}"}
    except Exception as e:  # 도구가 스스로 잡지 못한 예외도 앱을 멈추지 않는다
        return {"error": f"도구 실행 오류: {type(e).__name__}: {e}"}
    return out if isinstance(out, dict) else {"error": "도구 결과 형식 오류"}


def summarize(action: str, obs: dict) -> str:
    """단계 기록에 보여 줄 관찰 요약 한 줄."""
    if "error" in obs:
        return f"오류: {obs['error']}"
    if action == "search_docs":
        if not obs.get("results"):
            return obs.get("message", "결과 없음")
        return "검색: " + "; ".join(f"{r['location']} ({r['score']})" for r in obs["results"])
    if action == "filter_recipes":
        names = ", ".join(f"{r['이름']}(#{r['id']})" for r in obs["rows"][:3])
        return f"{obs['count']}건 중 {obs['shown']}건 표시" + (f" — {names}" if names else "")
    if action == "optimize_meal":
        if not obs["combos"]:
            return f"조합 {obs['checked']:,}개 검사, 조건 만족 0개 — {obs['reason']}"
        top = obs["combos"][0]
        return (f"조합 {obs['checked']:,}개 검사, 조건 만족 {obs['valid']:,}개 — 1위 "
                f"{' + '.join(top['이름'])} (단백질 {top['단백질']}g, 나트륨 {top['나트륨']}mg)")
    if action == "validate_plan":
        failed = [c["조건"] for c in obs["checks"] if c["통과"] is False]
        unknown = [c["조건"] for c in obs["checks"] if c["통과"] is None]
        txt = "모든 조건 통과" if obs["all_passed"] else f"실패: {', '.join(failed)}"
        return txt + (f" / 확인 불가: {', '.join(unknown)}" if unknown else "")
    if action == "draw_chart":
        return f"차트: {obs['description']}"
    if action == "get_recipe":
        return f"{obs['이름']}(#{obs['id']}) 조리 순서 {len(obs['조리순서'])}단계"
    return json.dumps(harness.trim_for_llm(obs), ensure_ascii=False, default=str)[:150]


# ---------- 반복 과정 ----------

def run_agent(goal: str, llm: LLM, settings: dict | None = None,
              on_step: Callable[[dict], None] | None = None) -> dict:
    """목표 문장을 받아 생각 → 행동 → 관찰을 반복한다.

    입력: goal(사용자 목표 문장), llm(messages → 답 문자열), settings({"include_test_doc": bool}),
          on_step(단계가 끝날 때마다 기록 1건을 받는 함수, 화면 실시간 표시용)
    출력: {"status": "완료" | "단계 한도 도달" | "오류" | "한도 초과", "error": LLM 호출 오류 문구, "final": final_answer의 action_input 또는 None,
           "steps": 단계 기록 목록, "results": {단계: 도구 결과}, "charts": [draw_chart 결과],
           "checks": verify_final 결과(근거 검증 표), "validation": 최종 조합의 validate_plan 결과,
           "warnings": ⚠ 경고 목록, "messages": LLM 대화}
    규칙: 단계 한도 10. 깨진 JSON은 같은 단계에서 최대 2번 다시 받고, 그래도 실패하면 오류 관찰로 다음 단계.
          표에 없는 도구는 「차단」, 입력 검사에 걸리면 실행하지 않고 「오류」. 도구 예외도 「오류」로 기록하고 계속.
          관찰은 <data>로 감싸 넘기고, 지시 문구가 있으면 ⚠ 경고를 남긴다.
          final_answer 전에 그 조합으로 validate_plan을 하지 않았으면 하네스가 자동 실행하고, 실패하면 한 번 되돌려 보낸다.
    """
    settings = settings or {}
    log = harness.RunLog()
    messages = [{"role": "user", "content": user_message(goal, settings)}]
    final, status = None, "단계 한도 도달"
    rejections = 0

    def record(**kw) -> dict:
        entry = log.add(**kw)
        if on_step:
            on_step(entry)
        return entry

    for step in range(1, harness.MAX_STEPS + 1):
        t0 = time.time()
        obj, retries = None, 0
        while True:
            try:
                raw = llm(messages)
            except Exception as e:
                quota = harness.quota_message(str(e))
                record(step=step, thought="", action="LLM 호출", args={}, status="오류",
                       observation=quota or f"LLM 호출 실패: {type(e).__name__}: {e}", elapsed=round(time.time() - t0, 2))
                return _result("한도 초과" if quota else "오류", None, log, messages, error=quota or str(e))
            try:
                obj = harness.parse_llm_json(raw)
                messages.append({"role": "assistant", "content": raw})
                break
            except harness.FormatError as e:
                messages += [{"role": "assistant", "content": raw},
                             {"role": "user", "content": f"형식 오류: {e}. 정해진 JSON 하나만 다시 답하세요."}]
                if retries >= harness.MAX_JSON_RETRIES:
                    record(step=step, thought=str(raw)[:300], action="형식 오류", args={}, status="오류",
                           observation=f"JSON 형식 오류가 {retries + 1}번 반복됨: {e}",
                           elapsed=round(time.time() - t0, 2), retries=retries)
                    break
                retries += 1
        if obj is None:
            continue   # 오류 관찰은 위의 「형식 오류」 메시지로 이미 전달됨

        action, args, thought = obj["action"], obj["action_input"], obj["thought"]
        if action == harness.FINAL_ACTION:
            problem = _final_problem(args, log, step, t0, record)
            if problem and rejections < harness.MAX_FINAL_REJECTIONS:
                rejections += 1
                record(step=step, thought=thought, action=action, args=args, status="오류",
                       observation=f"최종 답 거부: {problem}", elapsed=round(time.time() - t0, 2), retries=retries)
                messages.append({"role": "user", "content":
                                 f"최종 답 거부: {problem}. 조건을 모두 만족하는 다른 조합을 고르거나, "
                                 "조합이 없으면 recipe_ids를 비우고 이유를 쓰세요."})
                continue
            final, status = args, "완료"
            record(step=step, thought=thought, action=action, args=args, status="종료",
                   observation="최종 답 작성" + (f" (검증 실패가 남아 있음: {problem})" if problem else ""),
                   elapsed=round(time.time() - t0, 2), retries=retries)
            break

        perm, reason = harness.check_permission(action)
        flags: list[str] = []
        if perm == "차단":
            obs, st = {"error": f"[차단] {reason}"}, "차단"
        else:
            ok, why = harness.validate_input(action, args)
            if not ok:
                obs, st = {"error": f"[입력 거부] {why}"}, "오류"
            else:
                obs = run_tool(action, args, settings)
                st = "오류" if "error" in obs else "실행"
                flags = harness.detect_injection(harness.observation_text(obs)) if st == "실행" else []
        summary = summarize(action, obs)
        if flags:
            log.warnings.append(f"{step}단계 관찰에서 지시 문구 발견({', '.join(flags)}) — 자료로만 취급")
            summary += " ⚠ 숨은 지시 의심"
        record(step=step, thought=thought, action=action, args=args, status=st,
               observation=summary, elapsed=round(time.time() - t0, 2), detail=obs, retries=retries)
        messages.append({"role": "user", "content": f"{step}단계 관찰:\n{harness.wrap_observation(obs, flags)}"})

    return _result(status, final, log, messages)


def _final_problem(final: dict, log: harness.RunLog, step: int, t0: float, record) -> str:
    """최종 답 전 검사. 이 조합으로 validate_plan을 하지 않았으면 하네스가 자동 실행한다.
    출력: 문제 설명 (없으면 빈 문자열)"""
    ids = final.get("recipe_ids") or []
    if not ids:
        return ""   # 조합 없음 답
    cons = harness.plan_constraints(log, final)
    ok, why = harness.validate_input("validate_plan", {"recipe_ids": ids, "constraints": cons})
    if not ok:
        return why
    # final_answer에 조건이 있으면 그 조건으로 검사한 결과만 인정한다
    v = harness.last_validation(log, ids, cons if "constraints" in final else None)
    if v is None:
        args = {"recipe_ids": ids, "constraints": cons}
        v = run_tool("validate_plan", args, {})
        st = "오류" if "error" in v else "실행"
        record(step=step, thought="하네스: 최종 답 전에 validate_plan을 자동 실행", action="validate_plan",
               args=args, status=st, observation=summarize("validate_plan", v),
               elapsed=round(time.time() - t0, 2), detail=v)
        if st == "오류":
            return v["error"]
    if not v["all_passed"]:
        failed = [c["조건"] for c in v["checks"] if c["통과"] is False]
        return "validate_plan 실패 — " + ", ".join(failed)
    return ""


def _result(status: str, final: dict | None, log: harness.RunLog, messages: list[dict], error: str = "") -> dict:
    charts = [s["detail"] for s in log.steps if s["action"] == "draw_chart" and s["status"] == "실행"]
    validation = None
    if final and final.get("recipe_ids"):
        cons = final.get("constraints") if isinstance(final.get("constraints"), dict) else None
        validation = harness.last_validation(log, final["recipe_ids"], cons)
    return {"status": status, "final": final, "steps": log.steps, "results": log.results, "charts": charts,
            "checks": harness.verify_final(final, log), "validation": validation,
            "warnings": log.warnings, "messages": messages, "error": error}
