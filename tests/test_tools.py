"""데이터 도구 테스트 (AGENTS.md 3장 · 단계 ②).

- filter_recipes: df[(df.sodium <= x) & …]로 따로 구한 결과와 같은 id 집합 · 건수
- optimize_meal: 작은 후보 집합에서 itertools로 전부 계산한 결과와 NumPy 결과가 같음
- get_recipe: CSV 원문(MANUAL01~03)과 일치
"""
import sys
from itertools import combinations, product
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data_loader as dl  # noqa: E402
import tools  # noqa: E402


@pytest.fixture(scope="module")
def df():
    return dl.load_recipes()


@pytest.fixture(scope="module")
def ok(df):
    return df[~df["suspect"]]


# ---------- filter_recipes ----------

def test_filter_matches_separate_pandas(ok):
    res = tools.filter_recipes(category="반찬", max_sodium=200, min_protein=10, limit=1000)
    expected = ok[(ok.category == "반찬") & (ok.sodium <= 200) & (ok.protein >= 10)]
    assert res["count"] == len(expected)
    assert {r["id"] for r in res["rows"]} == set(expected["id"])


def test_filter_sorted_by_protein_and_limit(ok):
    res = tools.filter_recipes(category="반찬", max_sodium=200, limit=3)
    expected = (ok[(ok.category == "반찬") & (ok.sodium <= 200)]
                .sort_values(["protein", "sodium", "id"], ascending=[False, True, True]).head(3))
    assert [r["id"] for r in res["rows"]] == list(expected["id"])
    assert res["shown"] == 3
    assert set(res["rows"][0]) == {"id", "이름", "종류", "열량", "단백질", "나트륨"}


def test_filter_excludes_ingredient(ok):
    res = tools.filter_recipes(exclude_ingredients=["새우"], limit=2000)
    ids = {r["id"] for r in res["rows"]}
    assert not any("새우" in ok.loc[i, "ingredients"] for i in ids)
    expected = ok[ok.has_ingredients & ~ok.ingredients.str.contains("새우", regex=False)]
    assert ids == set(expected["id"])
    # 재료 정보가 없는 레시피는 확인할 수 없으므로 빼고, 뺀 건수를 알려 준다
    assert res["skipped_no_ingredients"] == int((~ok.has_ingredients).sum())


def test_filter_never_returns_suspect(df):
    res = tools.filter_recipes(limit=2000)
    assert res["count"] == int((~df.suspect).sum())
    assert not any(df.loc[r["id"], "suspect"] for r in res["rows"])


def test_filter_bad_category_returns_error():
    assert "error" in tools.filter_recipes(category="없는종류")
    assert "error" in tools.filter_recipes(cook_method="전자레인지")


# ---------- optimize_meal ----------

def _brute_force(d, slots, max_sodium=None, min_protein=None):
    """itertools로 모든 조합을 직접 계산한다 (검산용)."""
    per_slot = []
    for name, k in slots.items():
        pool = d[d.category == name]
        per_slot.append(list(combinations(pool["id"], k)))
    out = []
    for parts in product(*per_slot):
        rids = [i for p in parts for i in p]
        pro = d.loc[rids, "protein"].sum()
        na = d.loc[rids, "sodium"].sum()
        if (max_sodium is None or na <= max_sodium) and (min_protein is None or pro >= min_protein):
            out.append((round(pro, 1), round(na, 1), sorted(rids)))
    out.sort(key=lambda x: (-x[0], x[1]))
    return out


@pytest.fixture(scope="module")
def small_ids(ok):
    # 종류마다 앞쪽 몇 건만 써서 작은 후보 집합을 만든다
    pick = []
    for name, n in (("밥", 5), ("국&찌개", 5), ("반찬", 7)):
        pick += list(ok[ok.category == name]["id"].head(n))
    return pick


def test_optimize_matches_brute_force(ok, small_ids):
    slots = {"밥": 1, "국&찌개": 1, "반찬": 2}
    res = tools.optimize_meal(slots, candidate_ids=small_ids, max_sodium=900, min_protein=20, top_n=10)
    expected = _brute_force(ok.loc[small_ids], slots, max_sodium=900, min_protein=20)
    assert res["valid"] == len(expected)
    # 한 개만으로 상한을 넘는 레시피는 미리 빠지므로, 검사 조합 수 = 슬롯별 남은 후보로 만든 조합 수의 곱
    d = ok.loc[small_ids]
    n = {c: int(((d.category == c) & (d.sodium <= 900)).sum()) for c in slots}
    assert res["checked"] == n["밥"] * n["국&찌개"] * (n["반찬"] * (n["반찬"] - 1) // 2)
    got = [(c["단백질"], c["나트륨"]) for c in res["combos"]]
    assert got == [(p, n) for p, n, _ in expected[:10]]
    assert sorted(res["combos"][0]["recipe_ids"]) == expected[0][2]


def test_optimize_totals_equal_sum_of_recipes(ok):
    res = tools.optimize_meal({"밥": 1, "국&찌개": 1, "반찬": 2}, max_sodium=800, min_protein=25)
    assert res["combos"]
    for c in res["combos"]:
        rows = ok.loc[c["recipe_ids"]]
        assert c["단백질"] == round(rows.protein.sum(), 1)
        assert c["나트륨"] == round(rows.sodium.sum(), 1) <= 800
        assert c["열량"] == round(rows.kcal.sum(), 1)
        assert list(rows.category).count("반찬") == 2
        assert len(set(c["recipe_ids"])) == 4


def test_optimize_respects_exclusion_and_cap(ok):
    res = tools.optimize_meal({"밥": 1, "국&찌개": 1, "반찬": 2}, max_sodium=800, exclude_ingredients=["새우"])
    for c in res["combos"]:
        assert not any("새우" in ok.loc[i, "ingredients"] for i in c["recipe_ids"])
    assert all(n <= tools.MAX_CANDIDATES_PER_SLOT for n in res["candidates_per_slot"].values())


def test_optimize_no_solution_gives_reason(small_ids):
    # 슬롯마다 후보는 있지만 최소 합계가 상한을 넘는 경우: 밥 3.6 + 국 50.2 + 반찬 3개 3.86 = 57.66mg > 55mg
    res = tools.optimize_meal({"밥": 1, "국&찌개": 1, "반찬": 3}, max_sodium=55)
    assert res["combos"] == [] and res["valid"] == 0
    assert "최소 나트륨" in res["reason"]
    # SPEC.md 7장 테스트 3: 50mg이면 국&찌개 후보 자체가 없다 (가장 낮은 국이 50.2mg)
    res = tools.optimize_meal({"밥": 1, "국&찌개": 1, "반찬": 3}, max_sodium=50)
    assert res["combos"] == [] and "국&찌개 후보가 0건" in res["reason"]
    res = tools.optimize_meal({"밥": 1, "반찬": 2}, candidate_ids=small_ids, min_protein=10_000)
    assert res["combos"] == [] and "최대 단백질" in res["reason"]


def test_optimize_not_enough_candidates():
    res = tools.optimize_meal({"국&찌개": 2}, max_sodium=3)
    assert res["combos"] == [] and "후보가" in res["reason"]


def test_optimize_bad_slots_return_error():
    assert "error" in tools.optimize_meal({"디저트": 1})
    assert "error" in tools.optimize_meal({"반찬": 0})
    assert "error" in tools.optimize_meal({"반찬": 9})
    assert "error" in tools.optimize_meal([])


# ---------- get_recipe ----------

def test_get_recipe_matches_csv():
    raw = pd.read_csv(ROOT / "data" / "COOKRCP01.csv").set_index("RCP_SEQ")
    r = tools.get_recipe(28)
    assert r["이름"] == raw.loc[28, "RCP_NM"]
    assert [s["단계"] for s in r["조리순서"]][:3] == [1, 2, 3]
    for s in r["조리순서"][:3]:
        original = raw.loc[28, f"MANUAL{s['단계']:02d}"]
        assert dl.clean_step(original) == s["내용"]
    assert r["나트륨"] == round(raw.loc[28, "INFO_NA"], 1)


def test_get_recipe_unknown_id():
    assert "error" in tools.get_recipe(999999)


# ---------- 단계 ④: to_per_meal ----------

def test_to_per_meal_divides_by_three():
    r = tools.to_per_meal(2300)
    assert r["하루"] == 2300 and r["끼니 수"] == 3 and r["한 끼"] == round(2300 / 3, 1) == 766.7
    assert "3끼" in r["가정"]
    with pytest.raises(ValueError):
        tools.to_per_meal(-1)


def test_optimize_with_daily_values_equals_manual_division():
    slots = {"밥": 1, "국&찌개": 1, "반찬": 2}
    daily = tools.optimize_meal(slots, daily_max_sodium=2300, daily_min_protein=65)
    manual = tools.optimize_meal(slots, max_sodium=766.7, min_protein=21.7)
    assert daily["combos"] == manual["combos"]
    assert daily["기준 환산"]["나트륨"]["한 끼"] == 766.7
    assert "error" in tools.optimize_meal(slots, max_sodium=800, daily_max_sodium=2300)


# ---------- 단계 ④: validate_plan ----------

GOOD = [596, 606, 1074, 321]   # 321은 이상치(단백질 열량 초과) — 아래 테스트에서 일부러 사용
PLAN = [596, 606, 649, 1074]   # 밥 · 국&찌개 · 반찬 2 (테스트 2 조건의 1위 조합)
C2 = {"max_sodium": 800, "min_protein": 25, "exclude_ingredients": ["새우"], "no_tools": ["오븐"],
      "slots": {"밥": 1, "국&찌개": 1, "반찬": 2}}


def _check(res, name):
    return next(ch for ch in res["checks"] if ch["조건"] == name)


def test_validate_plan_passes_good_plan(ok):
    res = tools.validate_plan(PLAN, C2)
    assert res["all_passed"] and res["violations"] == []
    rows = ok.loc[PLAN]
    assert res["합계"] == {"열량": round(rows.kcal.sum(), 1), "단백질": round(rows.protein.sum(), 1),
                         "나트륨": round(rows.sodium.sum(), 1)}


def test_validate_plan_catches_sodium_over():
    res = tools.validate_plan(PLAN, {"max_sodium": 700})
    assert not res["all_passed"] and _check(res, "나트륨 합계")["통과"] is False


def test_validate_plan_catches_protein_short():
    assert _check(tools.validate_plan(PLAN, {"min_protein": 500}), "단백질 합계")["통과"] is False


def test_validate_plan_catches_excluded_ingredient():
    # #33은 새우가 들어간 국
    res = tools.validate_plan([596, 33, 649, 1074], {"exclude_ingredients": ["새우"]})
    assert _check(res, "제외 재료 「새우」")["통과"] is False
    assert any(v["recipe_id"] == 33 and v["위치"] == "재료 목록 · 레시피 #33" for v in res["violations"])


def test_validate_plan_catches_forbidden_tool_with_step_location():
    # #649 닭순대 6단계: 「김이 오른 찜통에서 …」 → 찜기 없음 위반 (찜통도 찜기로 봄)
    res = tools.validate_plan(PLAN, {"no_tools": ["찜기"]})
    assert _check(res, "조리도구 「찜기」 없음")["통과"] is False
    assert {"recipe_id": 649, "위치": "recipe_steps.md · 레시피 #649 · 6단계"}.items() <= res["violations"][0].items()
    # #28 2단계 믹서, #3244 전자레인지
    assert _check(tools.validate_plan([28], {"no_tools": ["믹서"]}), "조리도구 「믹서」 없음")["통과"] is False
    assert _check(tools.validate_plan([3244], {"no_tools": ["전자레인지"]}), "조리도구 「전자레인지」 없음")["통과"] is False


def test_validate_plan_microwave_does_not_match_orange(df):
    # 「렌지」만 찾으면 「오렌지」가 걸린다 → 낱말을 정해 두고 찾는지 확인
    orange = [int(i) for i in df.index if any("오렌지" in t for _, t in df.loc[i, "steps"])
              and not any("전자레인지" in t or "전자렌지" in t for _, t in df.loc[i, "steps"])][:3]
    assert orange
    assert _check(tools.validate_plan(orange, {"no_tools": ["전자레인지"]}), "조리도구 「전자레인지」 없음")["통과"]


def test_validate_plan_catches_suspect_and_bad_slots_and_missing():
    res = tools.validate_plan(GOOD, {"slots": {"밥": 1, "국&찌개": 1, "반찬": 2}})
    assert _check(res, "이상치 아님")["통과"] is False   # #321
    res = tools.validate_plan([596, 606, 1074], {"slots": {"밥": 1, "국&찌개": 1, "반찬": 2}})
    assert _check(res, "구성")["통과"] is False          # 반찬이 1개뿐
    res = tools.validate_plan([596, 999999], {})
    assert _check(res, "데이터에 있는 레시피")["통과"] is False
    assert _check(tools.validate_plan([596, 596], {}), "중복 없음")["통과"] is False


def test_validate_plan_all_violations_at_once():
    # AGENTS.md: 나트륨 초과 · 금지 재료 · 금지 조리도구를 모두 ❌로 판정
    res = tools.validate_plan([596, 33, 649, 28], {"max_sodium": 300, "exclude_ingredients": ["새우"],
                                                   "no_tools": ["찜기", "믹서"]})
    failed = {ch["조건"] for ch in res["checks"] if ch["통과"] is False}
    assert {"나트륨 합계", "제외 재료 「새우」", "조리도구 「찜기」 없음", "조리도구 「믹서」 없음"} <= failed
    assert not res["all_passed"]


def test_validate_plan_time():
    # #606 3단계 「약 2시간 정도 끓여」 = 120분, #649 6단계 「약 10분 정도 찐」 = 10분
    res = tools.validate_plan([606, 649], {"max_minutes": 60})
    assert _check(res, "조리 시간")["통과"] is False and "130분" in _check(res, "조리 시간")["실제값"]
    # 시간이 적힌 레시피만 있고 한도 이내면 통과, 시간이 안 적힌 레시피가 있으면 확인 불가(None)
    assert _check(tools.validate_plan([649], {"max_minutes": 30}), "조리 시간")["통과"] is True
    res = tools.validate_plan([649, 1074], {"max_minutes": 30})
    assert _check(res, "조리 시간")["통과"] is None and res["all_passed"]


def test_step_minutes_parsing():
    assert tools._step_minutes("20~25분 삶는다") == 25
    assert tools._step_minutes("1시간 불린 뒤 10분간 찐다") == 70
    assert tools._step_minutes("5분의 1 크기로 썬다") == 0


def test_validate_plan_rejects_unknown_constraint():
    assert "error" in tools.validate_plan(PLAN, {"max_salt": 3})
    assert "error" in tools.validate_plan([], {})


def test_validate_plan_daily_values():
    res = tools.validate_plan(PLAN, {"daily_max_sodium": 2300})
    assert _check(res, "나트륨 합계")["기준"] == "≤ 766.7 mg"
    assert res["기준 환산"]["나트륨"]["하루"] == 2300


# ---------- 단계 ④: draw_chart ----------

def test_draw_chart_values_equal_data(ok):
    res = tools.optimize_meal({"밥": 1, "국&찌개": 1, "반찬": 2}, max_sodium=800, top_n=3)
    combos = [c["recipe_ids"] for c in res["combos"]]
    out = tools.draw_chart(combos, max_sodium=800)
    spec = out["chart"].to_dict()
    data = next(iter(spec["datasets"].values()))
    # 차트에 들어간 값 = 데이터에서 따로 더한 값
    for row, ids in zip(data, combos):
        assert row["단백질"] == round(ok.loc[ids].protein.sum(), 1)
        assert row["나트륨"] == round(ok.loc[ids].sodium.sum(), 1)
    # 나트륨 상한 기준선
    rule = [d for d in spec["datasets"].values() if d and "상한" in d[0]]
    assert rule and rule[0][0]["상한"] == 800
    assert "나트륨 상한 800mg" in out["description"] and "조합 1" in out["description"]


def test_draw_chart_reports_over_limit():
    out = tools.draw_chart([[596, 606, 649, 1074]], max_sodium=700)
    assert "상한을 넘는 조합: 조합 1" in out["description"]


def test_draw_chart_bad_input():
    assert "error" in tools.draw_chart([])
    assert "error" in tools.draw_chart([[999999]])
    assert "error" in tools.draw_chart([[596]] * 6)
