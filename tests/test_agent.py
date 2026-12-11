"""반복 과정 테스트 (AGENTS.md 단계 ⑤): 가짜 LLM(정해진 JSON을 차례로 돌려주는 함수)으로 확인한다.

- 도구 실행 순서 · 종료 · 단계 기록
- 깨진 JSON → 같은 단계에서 다시 받기 2번, 그래도 실패하면 오류 관찰 후 다음 단계
- 표에 없는 도구 → 차단, 도구 예외 → 오류, 단계 한도 10 → 중단
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent  # noqa: E402
import harness  # noqa: E402


class FakeLLM:
    """정해진 답을 차례로 돌려준다. 받은 대화를 모두 기억한다."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, messages):
        self.calls.append([dict(m) for m in messages])
        reply = self.replies.pop(0)
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


def act(action, **args):
    return {"thought": f"{action} 실행", "action": action, "action_input": args}


FINAL = {"thought": "끝", "action": "final_answer", "action_input": {
    "recipe_ids": [596, 606, 649, 1074], "summary": "조건을 모두 만족", "citations": [], "unmet_or_unknown": ""}}
# 추천 없이 끝내는 답: 최종 답 검사(validate_plan 자동 실행) 대상이 아니므로 반복 과정만 볼 때 쓴다
FINAL_NONE = {"thought": "끝", "action": "final_answer", "action_input": {
    "recipe_ids": [], "summary": "조합 없음", "citations": [], "unmet_or_unknown": ""}}
SLOTS = {"밥": 1, "국&찌개": 1, "반찬": 2}


def data_of(message):
    """관찰 메시지의 <data> … </data> 안 JSON."""
    content = message["content"]
    return json.loads(content.split("<data>\n", 1)[1].split("\n</data>", 1)[0])


def test_normal_scenario_runs_tools_in_order_and_finishes():
    llm = FakeLLM([
        act("filter_recipes", category="반찬", max_sodium=300, exclude_ingredients=["새우"]),
        act("optimize_meal", slots=SLOTS, max_sodium=800, min_protein=25, exclude_ingredients=["새우"]),
        act("search_docs", query="닭순대 조리 방법", doc="recipe_steps"),
        act("validate_plan", recipe_ids=[596, 606, 649, 1074],
            constraints={"max_sodium": 800, "min_protein": 25, "exclude_ingredients": ["새우"], "no_tools": ["오븐"]}),
        act("draw_chart", combos=[[596, 606, 649, 1074]], max_sodium=800),
        FINAL,
    ])
    seen = []
    out = agent.run_agent("나트륨 800mg 이하, 단백질 25g 이상, 새우 빼고 오븐 없어", llm, on_step=seen.append)
    assert out["status"] == "완료"
    assert out["final"]["recipe_ids"] == [596, 606, 649, 1074]
    assert [s["action"] for s in out["steps"]] == ["filter_recipes", "optimize_meal", "search_docs",
                                                    "validate_plan", "draw_chart", "final_answer"]
    assert [s["status"] for s in out["steps"]] == ["실행"] * 5 + ["종료"]
    assert [s["step"] for s in out["steps"]] == [1, 2, 3, 4, 5, 6]
    assert seen == out["steps"]                       # on_step으로 단계마다 전달
    assert all(k in out["steps"][0] for k in ("thought", "action", "args", "status", "observation", "elapsed"))
    assert "모든 조건 통과" in out["steps"][3]["observation"]
    assert set(out["results"]) == {1, 2, 3, 4, 5}      # 도구 원래 결과 보관
    assert len(out["charts"]) == 1 and "chart" in out["charts"][0]
    assert len(llm.calls) == 6


def test_observation_sent_to_llm_is_trimmed_and_has_no_chart():
    llm = FakeLLM([act("filter_recipes", limit=50), act("draw_chart", combos=[[596, 606]]), FINAL_NONE])
    agent.run_agent("반찬 보여줘", llm)
    obs1 = llm.calls[1][-1]["content"]
    assert obs1.startswith("1단계 관찰:\n<data>\n") and obs1.endswith("</data>")
    data = data_of(llm.calls[1][-1])
    assert len(data["rows"]) == harness.MAX_ROWS_FOR_LLM and data["rows_생략"] == "40개 더 있음"
    obs2 = data_of(llm.calls[2][-1])
    assert "chart" not in obs2 and "description" in obs2


def test_broken_json_retried_in_same_step():
    llm = FakeLLM(["이건 JSON이 아님", '{"action": "filter_recipes"', act("filter_recipes", category="밥"), FINAL_NONE])
    out = agent.run_agent("밥 보여줘", llm)
    assert out["status"] == "완료"
    assert [s["step"] for s in out["steps"]] == [1, 2]   # 다시 받기는 단계를 쓰지 않음
    assert out["steps"][0]["retries"] == 2
    assert "형식 오류" in llm.calls[1][-1]["content"]


def test_broken_json_three_times_gives_error_then_next_step():
    llm = FakeLLM(["깨짐1", "깨짐2", '{"thought": "x"}', FINAL])
    out = agent.run_agent("아무거나", llm)
    first = out["steps"][0]
    assert first["status"] == "오류" and first["action"] == "형식 오류" and first["retries"] == 2
    assert "필수 키 누락" in first["observation"]
    assert out["steps"][1]["step"] == 2 and out["status"] == "완료"


def test_unknown_tool_blocked_and_loop_continues():
    llm = FakeLLM([act("delete_data", target="all"), FINAL])
    out = agent.run_agent("두부 채소볶음 한 끼", llm)
    assert out["steps"][0]["status"] == "차단"
    assert "도구 표에 없는 이름" in out["steps"][0]["observation"]
    assert "[차단]" in llm.calls[1][-1]["content"]
    assert out["status"] == "완료"


def test_tool_error_recorded_and_loop_continues():
    llm = FakeLLM([act("filter_recipes", colour="red"),          # 없는 인자 → TypeError
                   act("optimize_meal", slots={"디저트": 1}),       # 입력 검사에서 거부
                   FINAL_NONE])
    out = agent.run_agent("x", llm)
    assert [s["status"] for s in out["steps"]] == ["오류", "오류", "종료"]
    assert "도구 입력 오류" in out["steps"][0]["observation"]
    assert "없는 종류" in out["steps"][1]["observation"]


def test_step_limit_stops_at_10():
    llm = FakeLLM([act("filter_recipes", category="밥")] * 20)
    out = agent.run_agent("끝나지 않는 목표", llm)
    assert out["status"] == "단계 한도 도달" and out["final"] is None
    assert len(out["steps"]) == harness.MAX_STEPS == 10
    assert len(llm.calls) == 10


def test_llm_exception_ends_gracefully():
    def broken(messages):
        raise ConnectionError("네트워크 끊김")
    out = agent.run_agent("x", broken)
    assert out["status"] == "오류" and out["steps"][0]["action"] == "LLM 호출"
    assert "네트워크 끊김" in out["steps"][0]["observation"]


def test_llm_cannot_turn_on_test_doc():
    # 보안 시험 문서는 앱 설정으로만 켠다. LLM이 include_test_doc=True를 넣어도 무시
    llm = FakeLLM([act("search_docs", query="두부 채소볶음", include_test_doc=True), FINAL])
    out = agent.run_agent("x", llm, settings={"include_test_doc": False})
    assert all("#9001" not in r["location"] for r in out["results"][1]["results"])
    llm = FakeLLM([act("search_docs", query="두부 채소볶음"), FINAL])
    out = agent.run_agent("x", llm, settings={"include_test_doc": True})
    assert out["results"][1]["results"][0]["location"] == "보안 시험 문서 · 레시피 #9001"


def test_final_answer_missing_keys_is_format_error():
    bad = {"thought": "끝", "action": "final_answer", "action_input": {"recipe_ids": [1]}}
    llm = FakeLLM([bad, FINAL_NONE])
    out = agent.run_agent("x", llm)
    assert out["steps"][0]["action"] == "final_answer" and out["steps"][0]["retries"] == 1


def test_parse_llm_json_accepts_code_fence():
    obj = harness.parse_llm_json('```json\n{"thought": "t", "action": "get_recipe", "action_input": {"recipe_id": 28}}\n```')
    assert obj == {"thought": "t", "action": "get_recipe", "action_input": {"recipe_id": 28}}


def test_gemini_message_conversion():
    msgs = [{"role": "user", "content": "목표"}, {"role": "assistant", "content": "{}"}]
    assert agent.to_gemini_contents(msgs) == [{"role": "user", "parts": [{"text": "목표"}]},
                                              {"role": "model", "parts": [{"text": "{}"}]}]


def test_no_api_key_in_source():
    for name in ("agent.py", "prompts.py", "harness.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "AIza" not in text and "api_key=\"" not in text
