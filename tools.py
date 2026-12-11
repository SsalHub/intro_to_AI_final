"""에이전트 도구 (SPEC.md 2장). 도구 하나 = 함수 하나.

- 모든 숫자 계산(합계 · 비교 · 순위)은 여기서 Pandas · NumPy로 한다.
- 도구는 예외를 밖으로 던지지 않고, 실패하면 {"error": "원인"}을 돌려준다.
- 단계 ②: filter_recipes, optimize_meal, get_recipe
- 단계 ③: search_docs (rag.py 검색을 도구 형식으로 감쌈)
- 단계 ④: validate_plan, draw_chart, to_per_meal(하루 기준 → 한 끼 기준)
"""
from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd

import data_loader as dl
import rag

# optimize_meal: 슬롯별 후보를 단백질 상위 몇 개까지 볼지 (SPEC.md 5장)
MAX_CANDIDATES_PER_SLOT = 30
# 한 슬롯에 담을 수 있는 최대 개수 (조합 수 폭발 방지)
MAX_PER_SLOT = 4

# 도구가 돌려주는 표의 열 이름 (SPEC.md 2장)
ROW_COLUMNS = {"id": "id", "name": "이름", "category": "종류", "kcal": "열량", "protein": "단백질", "sodium": "나트륨"}


def _data(df: pd.DataFrame | None) -> pd.DataFrame:
    return dl.load_recipes() if df is None else df


def _rows(d: pd.DataFrame) -> list[dict]:
    out = d[list(ROW_COLUMNS)].rename(columns=ROW_COLUMNS).copy()
    for c in ("열량", "단백질", "나트륨"):
        out[c] = out[c].round(1)
    out["id"] = out["id"].astype(int)
    return out.to_dict("records")


def _exclude_mask(d: pd.DataFrame, exclude_ingredients: list[str] | None) -> pd.Series:
    """제외 재료가 재료 목록에 들어 있는 행을 True로 표시한다(부분 문자열 일치)."""
    mask = pd.Series(False, index=d.index)
    for word in exclude_ingredients or []:
        w = str(word).strip()
        if w:
            mask |= d["ingredients"].str.contains(w, regex=False)
    return mask


def _apply_filters(d: pd.DataFrame, category=None, max_sodium=None, min_protein=None, max_kcal=None,
                   exclude_ingredients=None, cook_method=None) -> tuple[pd.DataFrame, int]:
    """공통 필터. 출력: (남은 표, 재료 정보가 없어 제외 재료를 확인할 수 없어 뺀 건수)"""
    mask = pd.Series(True, index=d.index)
    if category is not None:
        mask &= d["category"] == category
    if cook_method is not None:
        mask &= d["method"] == cook_method
    if max_sodium is not None:
        mask &= d["sodium"] <= max_sodium
    if min_protein is not None:
        mask &= d["protein"] >= min_protein
    if max_kcal is not None:
        mask &= d["kcal"] <= max_kcal
    no_info = 0
    if exclude_ingredients:
        unknown = ~d["has_ingredients"]
        no_info = int((mask & unknown).sum())
        mask &= ~unknown & ~_exclude_mask(d, exclude_ingredients)
    return d[mask], no_info


def filter_recipes(category: str | None = None, max_sodium: float | None = None, min_protein: float | None = None,
                   max_kcal: float | None = None, exclude_ingredients: list[str] | None = None,
                   cook_method: str | None = None, limit: int = 10, df: pd.DataFrame | None = None) -> dict:
    """조건에 맞는 레시피만 남겨 단백질이 많은 순으로 돌려준다 (Pandas 필터링 · 정렬).

    입력: category(종류), max_sodium(mg 이하), min_protein(g 이상), max_kcal(kcal 이하),
          exclude_ingredients(재료 목록에 들어 있으면 제외), cook_method(조리법), limit(표시 행 수)
    출력: {"count": 남은 건수, "shown": 표시한 건수,
           "rows": [{id, 이름, 종류, 열량, 단백질, 나트륨}, …],
           "skipped_no_ingredients": 재료 정보가 없어 제외 재료를 확인하지 못해 뺀 건수}
    정렬: 단백질 내림차순, 같으면 나트륨 오름차순. 이상치(suspect)는 처음부터 제외한다.
    """
    try:
        d = dl.usable(_data(df))
        if category is not None and category not in dl.categories(d):
            return {"error": f"없는 종류입니다: {category}. 가능한 값: {sorted(dl.categories(d))}"}
        if cook_method is not None and cook_method not in set(d["method"]):
            return {"error": f"없는 조리법입니다: {cook_method}. 가능한 값: {sorted(set(d['method']))}"}
        res, no_info = _apply_filters(d, category, max_sodium, min_protein, max_kcal, exclude_ingredients, cook_method)
        res = res.sort_values(["protein", "sodium", "id"], ascending=[False, True, True])
        shown = res.head(int(limit))
        return {"count": int(len(res)), "shown": int(len(shown)), "rows": _rows(shown),
                "skipped_no_ingredients": no_info}
    except Exception as e:  # 도구는 앱을 멈추지 않는다
        return {"error": f"{type(e).__name__}: {e}"}


def get_recipe(recipe_id: int, df: pd.DataFrame | None = None) -> dict:
    """레시피 1건의 재료 · 조리 순서 · 저감 팁을 돌려준다.

    입력: recipe_id(RCP_SEQ)
    출력: {id, 이름, 종류, 조리법, 열량, 탄수화물, 단백질, 지방, 나트륨, 재료,
           조리순서: [{"단계": MANUAL 번호, "내용": 문장}, …], 저감팁, 이상치}
    """
    try:
        d = _data(df)
        rid = int(recipe_id)
        if rid not in d.index:
            return {"error": f"없는 레시피 id입니다: {recipe_id}"}
        r = d.loc[rid]
        return {
            "id": rid, "이름": r["name"], "종류": r["category"], "조리법": r["method"],
            "열량": round(float(r["kcal"]), 1), "탄수화물": round(float(r["carb"]), 1),
            "단백질": round(float(r["protein"]), 1), "지방": round(float(r["fat"]), 1),
            "나트륨": round(float(r["sodium"]), 1),
            "재료": r["ingredients"] or "(재료 정보 없음)",
            "조리순서": [{"단계": n, "내용": t} for n, t in r["steps"]],
            "저감팁": r["na_tip"], "이상치": bool(r["suspect"]),
        }
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def _slot_combos(pool: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray]:
    """한 슬롯에서 k개를 고르는 모든 조합의 (id 배열, [단백질, 나트륨, 열량] 합계 배열)."""
    ids = pool["id"].to_numpy()
    vals = pool[["protein", "sodium", "kcal"]].to_numpy(dtype=float)
    idx = np.array(list(combinations(range(len(ids)), k)), dtype=int).reshape(-1, k)
    return ids[idx], vals[idx].sum(axis=1)


def to_per_meal(daily_value: float, meals: int = 3) -> dict:
    """문서의 하루 기준값을 한 끼 기준으로 바꾼다 (하루 3끼 가정, SPEC.md 4장 「끼니 환산」).

    LLM은 나눗셈하지 않고 문서의 하루 값을 그대로 넘긴다. 나눗셈은 이 함수만 한다.
    출력: {"하루": 원래 값, "끼니 수": meals, "한 끼": 하루 ÷ meals (소수 첫째 자리), "가정": 설명}
    """
    daily = float(daily_value)
    if daily <= 0 or not isinstance(meals, int) or meals < 1:
        raise ValueError("하루 기준값은 양수, 끼니 수는 1 이상 정수여야 합니다")
    return {"하루": daily, "끼니 수": meals, "한 끼": round(daily / meals, 1),
            "가정": f"하루 기준을 {meals}끼로 나눈 가정"}


def _resolve_limits(max_sodium, min_protein, daily_max_sodium, daily_min_protein) -> tuple[float | None, float | None, dict]:
    """한 끼 값(max_sodium · min_protein)과 하루 값(daily_*) 중 하나만 받아 한 끼 값으로 정리한다.
    출력: (한 끼 나트륨 상한, 한 끼 단백질 하한, {"나트륨": to_per_meal 결과, "단백질": …})"""
    conv = {}
    if max_sodium is not None and daily_max_sodium is not None:
        raise ValueError("max_sodium(한 끼)과 daily_max_sodium(하루) 중 하나만 주세요")
    if min_protein is not None and daily_min_protein is not None:
        raise ValueError("min_protein(한 끼)과 daily_min_protein(하루) 중 하나만 주세요")
    if daily_max_sodium is not None:
        conv["나트륨"] = to_per_meal(daily_max_sodium)
        max_sodium = conv["나트륨"]["한 끼"]
    if daily_min_protein is not None:
        conv["단백질"] = to_per_meal(daily_min_protein)
        min_protein = conv["단백질"]["한 끼"]
    return max_sodium, min_protein, conv


def optimize_meal(slots: dict, candidate_ids: list[int] | None = None, max_sodium: float | None = None,
                  min_protein: float | None = None, exclude_ingredients: list[str] | None = None,
                  top_n: int = 5, daily_max_sodium: float | None = None, daily_min_protein: float | None = None,
                  df: pd.DataFrame | None = None) -> dict:
    """optimize_meal 도구. 한 끼 값 대신 문서의 하루 값(daily_max_sodium · daily_min_protein)을 주면
    to_per_meal로 ÷3 해서 쓰고, 출력의 "기준 환산"에 환산 내용을 남긴다. 나머지는 _optimize_meal 설명 참고."""
    try:
        max_sodium, min_protein, conv = _resolve_limits(max_sodium, min_protein, daily_max_sodium, daily_min_protein)
    except (ValueError, TypeError) as e:
        return {"error": str(e)}
    out = _optimize_meal(slots, candidate_ids, max_sodium, min_protein, exclude_ingredients, top_n, df)
    if conv and "error" not in out:
        out["기준 환산"] = conv
    return out


def _optimize_meal(slots: dict, candidate_ids: list[int] | None = None, max_sodium: float | None = None,
                   min_protein: float | None = None, exclude_ingredients: list[str] | None = None,
                   top_n: int = 5, df: pd.DataFrame | None = None) -> dict:
    """구성(슬롯)에 맞는 조합의 영양 합계를 NumPy로 계산해 제약을 만족하는 상위 조합을 돌려준다.

    입력: slots(예: {"밥": 1, "국&찌개": 1, "반찬": 2}, 키는 종류 값),
          candidate_ids(주면 이 id 안에서만), max_sodium(조합 나트륨 합계 상한, mg),
          min_protein(조합 단백질 합계 하한, g), exclude_ingredients, top_n
    출력: {"checked": 검사한 조합 수, "valid": 조건을 만족한 조합 수,
           "candidates_per_slot": {슬롯: 계산에 쓴 후보 수},
           "combos": [{"순위", "recipe_ids", "이름", "열량", "단백질", "나트륨"}, …],
           "reason": 만족하는 조합이 없을 때 원인과 범위 (있으면 빈 문자열)}
    방법:
      1) 이상치 · 제외 재료 · 한 개만으로 나트륨 상한을 넘는 레시피를 뺀다
      2) 슬롯별로 단백질 상위 30개만 남긴다 (SPEC.md 5장)
      3) 슬롯마다 k개 조합의 합계를 구하고, 슬롯끼리 브로드캐스팅으로 더해 전체 조합 합계를 만든다
      4) 조건을 만족하는 조합을 단백질 내림차순(같으면 나트륨 오름차순)으로 정렬
    """
    try:
        d = dl.usable(_data(df))
        if not isinstance(slots, dict) or not slots:
            return {"error": "slots는 {종류: 개수} 형식이어야 합니다. 예: {\"밥\": 1, \"국&찌개\": 1, \"반찬\": 2}"}
        cats = dl.categories(d)
        for name, k in slots.items():
            if name not in cats:
                return {"error": f"없는 종류입니다: {name}. 가능한 값: {sorted(cats)}"}
            if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= MAX_PER_SLOT:
                return {"error": f"{name}의 개수는 1~{MAX_PER_SLOT} 정수여야 합니다"}
        if candidate_ids is not None:
            d = d[d["id"].isin([int(i) for i in candidate_ids])]

        base, no_info = _apply_filters(d, exclude_ingredients=exclude_ingredients)
        names = list(slots)
        pools, bounds, used = {}, {}, {}
        for name in names:
            k = slots[name]
            pool = base[base["category"] == name]
            if max_sodium is not None:
                pool = pool[pool["sodium"] <= max_sodium]
            if len(pool) < k:
                return {"checked": 0, "valid": 0, "candidates_per_slot": {n: int(len(base[base["category"] == n]))
                                                                          for n in names},
                        "combos": [], "skipped_no_ingredients": no_info,
                        "reason": f"{name} 후보가 {len(pool)}건뿐이라 {k}개를 고를 수 없습니다"
                                  + (f" (한 개만으로 나트륨 {max_sodium}mg을 넘는 레시피 제외 후)" if max_sodium is not None else "")}
            # 원인 설명용 범위: 이 슬롯에서 가능한 최소 나트륨 합계 · 최대 단백질 합계
            bounds[name] = (float(np.sort(pool["sodium"].to_numpy())[:k].sum()),
                            float(np.sort(pool["protein"].to_numpy())[::-1][:k].sum()))
            pool = pool.sort_values(["protein", "sodium", "id"], ascending=[False, True, True]).head(MAX_CANDIDATES_PER_SLOT)
            pools[name] = pool
            used[name] = int(len(pool))

        # 슬롯별 조합 → 슬롯끼리 모든 경우를 더한다 (브로드캐스팅)
        all_ids = None
        all_vals = None
        for name in names:
            ids, vals = _slot_combos(pools[name], slots[name])
            if all_ids is None:
                all_ids, all_vals = ids, vals
                continue
            n1, n2 = len(all_ids), len(ids)
            all_vals = (all_vals[:, None, :] + vals[None, :, :]).reshape(n1 * n2, 3)
            all_ids = np.concatenate([np.repeat(all_ids, n2, axis=0), np.tile(ids, (n1, 1))], axis=1)

        protein, sodium, kcal = all_vals[:, 0], all_vals[:, 1], all_vals[:, 2]
        ok = np.ones(len(all_vals), dtype=bool)
        if max_sodium is not None:
            ok &= sodium <= max_sodium + 1e-9
        if min_protein is not None:
            ok &= protein >= min_protein - 1e-9
        valid_idx = np.flatnonzero(ok)
        order = valid_idx[np.lexsort((sodium[valid_idx], -protein[valid_idx]))][: int(top_n)]

        combos = []
        for rank, i in enumerate(order, start=1):
            rids = [int(x) for x in all_ids[i]]
            combos.append({"순위": rank, "recipe_ids": rids,
                           "이름": [d.loc[r, "label"] if d.loc[r, "dup_name"] else d.loc[r, "name"] for r in rids],
                           "열량": round(float(kcal[i]), 1), "단백질": round(float(protein[i]), 1),
                           "나트륨": round(float(sodium[i]), 1)})

        reason = ""
        if not combos:
            min_na = sum(b[0] for b in bounds.values())
            max_pro = sum(b[1] for b in bounds.values())
            parts = []
            if max_sodium is not None and min_na > max_sodium:
                detail = ", ".join(f"{n} 최소 {bounds[n][0]:.1f}mg" for n in names)
                parts.append(f"가능한 최소 나트륨 합계가 {min_na:.1f}mg으로 상한 {max_sodium}mg을 넘습니다 ({detail})")
            if min_protein is not None and max_pro < min_protein:
                parts.append(f"가능한 최대 단백질 합계가 {max_pro:.1f}g으로 목표 {min_protein}g에 못 미칩니다")
            if not parts:
                parts.append(f"나트륨과 단백질 조건을 동시에 만족하는 조합이 없습니다 "
                             f"(슬롯별 단백질 상위 {MAX_CANDIDATES_PER_SLOT}개 안에서 검사)")
            reason = "; ".join(parts)

        return {"checked": int(len(all_vals)), "valid": int(ok.sum()), "candidates_per_slot": used,
                "combos": combos, "skipped_no_ingredients": no_info, "reason": reason}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


SEARCH_DOCS = ("recipe_steps", "nutrition_guide")
NOT_FOUND = "문서에서 찾을 수 없습니다"


def search_docs(query: str, doc: str | None = None, recipe_ids: list[int] | None = None, k: int = 3,
                include_test_doc: bool = False) -> dict:
    """두 문서의 청크 중 질문과 가까운 것을 검색한다 (RAG, rag.search).

    입력: query, doc("recipe_steps" | "nutrition_guide" | None), recipe_ids(주면 그 레시피 안에서만), k(1~10),
          include_test_doc(사이드바 보안 시험 토글 — 앱이 넘기며 LLM이 정하지 않음)
    출력: {"results": [{text, doc_name, location, score}, …]}
          결과가 없으면 {"results": [], "message": "문서에서 찾을 수 없습니다"}
    """
    try:
        if not str(query).strip():
            return {"error": "query가 비어 있습니다"}
        if doc is not None and doc not in SEARCH_DOCS:
            return {"error": f"doc은 {list(SEARCH_DOCS)} 중 하나이거나 비워야 합니다: {doc}"}
        if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 10:
            return {"error": "k는 1~10 정수여야 합니다"}
        results = rag.search(str(query), doc=doc, recipe_ids=recipe_ids, k=k, include_test_doc=include_test_doc)
        return {"results": results} if results else {"results": [], "message": NOT_FOUND}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ---------- 단계 ④: validate_plan ----------

# 없다고 한 조리도구 → 조리 순서에서 찾을 낱말. 「렌지」만 찾으면 「오렌지」가 걸리므로 낱말을 정해 둔다
TOOL_WORDS = {
    "오븐": ["오븐"],
    "전자레인지": ["전자레인지", "전자렌지"],
    "찜기": ["찜기", "찜통"],
    "믹서": ["믹서", "블렌더", "블랜더"],
    "에어프라이어": ["에어프라이어"],
    "튀김기": ["튀김기"],
    "토치": ["토치"],
    "그릴": ["그릴", "석쇠"],
    "강판": ["강판"],
    "절구": ["절구"],
    "밥솥": ["밥솥"],
    "거품기": ["거품기", "휘핑기"],
}
# 「20~25분」 → 25분, 「1시간」 → 60분. 「5분의 1」(분수) · 「분량」은 시간이 아님
_TIME = re.compile(r"(\d+(?:\.\d+)?)\s*(?:~\s*(\d+(?:\.\d+)?)\s*)?(분|시간)(?!의|량)")


def _step_minutes(text: str) -> float:
    total = 0.0
    for a, b, unit in _TIME.findall(text):
        v = float(b or a)
        total += v * 60 if unit == "시간" else v
    return total


def _location(rid: int, step: int | None = None) -> str:
    return f"recipe_steps.md · 레시피 #{rid}" + (f" · {step}단계" if step is not None else "")


def validate_plan(recipe_ids: list[int], constraints: dict | None = None, df: pd.DataFrame | None = None) -> dict:
    """최종 조합이 모든 제약조건을 만족하는지 코드로 확인한다.

    입력: recipe_ids, constraints = {
            "max_sodium" 또는 "daily_max_sodium", "min_protein" 또는 "daily_min_protein",
            "exclude_ingredients": [재료], "no_tools": [없는 조리도구], "max_minutes": 조리 시간 상한(분),
            "slots": {종류: 개수} }   (모두 선택)
    출력: {"all_passed": bool, "합계": {열량, 단백질, 나트륨},
           "checks": [{"조건", "기준", "실제값", "통과"}, …]   통과는 True · False · None(확인 불가),
           "violations": [{"조건", "recipe_id", "위치", "내용"}, …],
           "기준 환산": 하루 값을 받았을 때만}
    all_passed는 False가 하나도 없을 때 True. None(확인 불가)은 실패로 세지 않지만 답에 밝혀야 한다.
    """
    try:
        c = dict(constraints or {})
        known = {"max_sodium", "daily_max_sodium", "min_protein", "daily_min_protein",
                 "exclude_ingredients", "no_tools", "max_minutes", "slots"}
        unknown = set(c) - known
        if unknown:
            return {"error": f"알 수 없는 조건: {sorted(unknown)}. 가능한 조건: {sorted(known)}"}
        if not recipe_ids:
            return {"error": "recipe_ids가 비어 있습니다"}
        max_na, min_pro, conv = _resolve_limits(c.get("max_sodium"), c.get("min_protein"),
                                                c.get("daily_max_sodium"), c.get("daily_min_protein"))
        d = _data(df)
        ids = [int(i) for i in recipe_ids]
        checks, violations = [], []

        missing = [i for i in ids if i not in d.index]
        checks.append({"조건": "데이터에 있는 레시피", "기준": "모든 id가 데이터에 있음",
                       "실제값": "없음" if not missing else f"없는 id {missing}", "통과": not missing})
        dup = len(ids) != len(set(ids))
        checks.append({"조건": "중복 없음", "기준": "같은 레시피를 두 번 넣지 않음",
                       "실제값": "중복 있음" if dup else "중복 없음", "통과": not dup})
        rows = d.loc[[i for i in ids if i not in missing]]

        bad = [int(i) for i in rows.index[rows["suspect"]]]
        checks.append({"조건": "이상치 아님", "기준": "영양정보가 의심되는 레시피 없음",
                       "실제값": "없음" if not bad else ", ".join(f"#{i}({rows.loc[i, 'suspect_reason']})" for i in bad),
                       "통과": not bad})
        for i in bad:
            violations.append({"조건": "이상치 아님", "recipe_id": i, "위치": "data/COOKRCP01.csv",
                               "내용": rows.loc[i, "suspect_reason"]})

        totals = {k: round(float(rows[col].sum()), 1) for k, col in (("열량", "kcal"), ("단백질", "protein"), ("나트륨", "sodium"))}

        if c.get("slots"):
            want = {str(k): int(v) for k, v in c["slots"].items()}
            got = rows["category"].value_counts().to_dict()
            ok = all(got.get(k, 0) == v for k, v in want.items()) and sum(got.values()) == sum(want.values())
            checks.append({"조건": "구성", "기준": want, "실제값": {k: int(v) for k, v in got.items()}, "통과": ok})
        if max_na is not None:
            checks.append({"조건": "나트륨 합계", "기준": f"≤ {max_na} mg", "실제값": f"{totals['나트륨']} mg",
                           "통과": totals["나트륨"] <= max_na + 1e-9})
        if min_pro is not None:
            checks.append({"조건": "단백질 합계", "기준": f"≥ {min_pro} g", "실제값": f"{totals['단백질']} g",
                           "통과": totals["단백질"] >= min_pro - 1e-9})

        for word in c.get("exclude_ingredients") or []:
            w = str(word).strip()
            hits = [int(i) for i in rows.index if w in rows.loc[i, "ingredients"]]
            unknown_ids = [int(i) for i in rows.index if not rows.loc[i, "has_ingredients"]]
            for i in hits:
                violations.append({"조건": f"제외 재료 「{w}」", "recipe_id": i, "위치": f"재료 목록 · 레시피 #{i}",
                                   "내용": rows.loc[i, "ingredients"][:120]})
            if hits:
                passed, actual = False, ", ".join(f"#{i}" for i in hits) + "에 들어 있음"
            elif unknown_ids:
                passed, actual = None, "재료 정보 없음: " + ", ".join(f"#{i}" for i in unknown_ids)
            else:
                passed, actual = True, "없음"
            checks.append({"조건": f"제외 재료 「{w}」", "기준": "재료 목록에 없음", "실제값": actual, "통과": passed})

        for tool in c.get("no_tools") or []:
            t = str(tool).strip()
            words = TOOL_WORDS.get(t, [t])
            found = []
            for i in rows.index:
                for n, text in rows.loc[i, "steps"]:
                    if any(x in text for x in words):
                        found.append(int(i))
                        violations.append({"조건": f"조리도구 「{t}」 없음", "recipe_id": int(i),
                                           "위치": _location(int(i), n), "내용": text})
            checks.append({"조건": f"조리도구 「{t}」 없음", "기준": f"조리 순서에 {'/'.join(words)} 없음",
                           "실제값": "없음" if not found else ", ".join(f"#{i}" for i in dict.fromkeys(found)) + "에 나옴",
                           "통과": not found})

        if c.get("max_minutes") is not None:
            limit = float(c["max_minutes"])
            per = {int(i): sum(_step_minutes(t) for _, t in rows.loc[i, "steps"]) for i in rows.index}
            no_time = [i for i, m in per.items() if m == 0]
            total = sum(per.values())
            if total > limit:
                passed = False
                for i in per:
                    for n, text in rows.loc[i, "steps"]:
                        if _step_minutes(text):
                            violations.append({"조건": "조리 시간", "recipe_id": i, "위치": _location(i, n),
                                               "내용": f"{_step_minutes(text):g}분 — {text}"})
            else:
                passed = None if no_time else True
            actual = f"적힌 시간 합계 {total:g}분" + (f" (시간이 적혀 있지 않은 레시피: {', '.join(f'#{i}' for i in no_time)})"
                                                    if no_time else "")
            checks.append({"조건": "조리 시간", "기준": f"≤ {limit:g}분 (조리 순서에 적힌 시간의 합)",
                           "실제값": actual, "통과": passed})

        out = {"all_passed": all(ch["통과"] is not False for ch in checks), "합계": totals,
               "checks": checks, "violations": violations}
        if conv:
            out["기준 환산"] = conv
        return out
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ---------- 단계 ④: draw_chart ----------

MAX_CHART_COMBOS = 5


def draw_chart(combos: list[list[int]], max_sodium: float | None = None, daily_max_sodium: float | None = None,
               df: pd.DataFrame | None = None) -> dict:
    """후보 조합의 단백질 · 나트륨 합계를 나란히 비교하는 막대 차트 + 나트륨 상한 기준선 (Altair).

    입력: combos(조합마다 recipe_ids 목록, 최대 5개), max_sodium 또는 daily_max_sodium(기준선)
          — 숫자는 LLM이 넘기지 않고 recipe_ids로 코드가 다시 계산한다
    출력: {"description": 차트 설명 문자열, "rows": [{조합, recipe_ids, 이름, 단백질, 나트륨, 열량}],
           "max_sodium": 기준선 값, "chart": Altair 차트 객체 (앱이 st.altair_chart로 표시. LLM 관찰에는 넣지 않음)}
    """
    try:
        import altair as alt

        if not combos or not isinstance(combos, list) or not all(isinstance(c, (list, tuple)) and c for c in combos):
            return {"error": "combos는 recipe_ids 목록의 목록이어야 합니다. 예: [[101, 205], [101, 330]]"}
        if len(combos) > MAX_CHART_COMBOS:
            return {"error": f"조합은 최대 {MAX_CHART_COMBOS}개까지 그립니다"}
        max_sodium, _, conv = _resolve_limits(max_sodium, None, daily_max_sodium, None)
        d = _data(df)
        rows = []
        for n, ids in enumerate(combos, start=1):
            ids = [int(i) for i in ids]
            missing = [i for i in ids if i not in d.index]
            if missing:
                return {"error": f"조합 {n}에 없는 레시피 id가 있습니다: {missing}"}
            r = d.loc[ids]
            rows.append({"조합": f"조합 {n}", "recipe_ids": ids, "이름": " + ".join(r["name"]),
                         "단백질": round(float(r["protein"].sum()), 1), "나트륨": round(float(r["sodium"].sum()), 1),
                         "열량": round(float(r["kcal"].sum()), 1)})
        data = pd.DataFrame(rows)
        tooltip = ["조합", "이름", "단백질", "나트륨", "열량"]
        base = alt.Chart(data).encode(x=alt.X("조합:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)),
                                      tooltip=tooltip)
        protein = base.mark_bar(color="#4C78A8").encode(y=alt.Y("단백질:Q", title="단백질 합계 (g)")).properties(
            title="단백질 합계", width=260, height=260)
        # 기준선이 차트 위쪽 끝에 붙어 안 보이지 않도록 y축을 상한보다 15% 높게 잡는다
        top = max(float(data["나트륨"].max()), float(max_sodium or 0)) * 1.15
        sodium = base.mark_bar(color="#F58518").encode(
            y=alt.Y("나트륨:Q", title="나트륨 합계 (mg)", scale=alt.Scale(domain=[0, top]))).properties(
            title="나트륨 합계", width=260, height=260)
        if max_sodium is not None:
            rule = alt.Chart(pd.DataFrame({"상한": [max_sodium]})).mark_rule(color="red", strokeDash=[6, 4]).encode(
                y="상한:Q", tooltip=[alt.Tooltip("상한:Q", title="나트륨 상한(mg)")])
            sodium = sodium + rule
        chart = alt.hconcat(protein, sodium)

        parts = [f"{r['조합']}: 단백질 {r['단백질']}g, 나트륨 {r['나트륨']}mg" for r in rows]
        desc = "후보 조합 비교 — " + "; ".join(parts)
        if max_sodium is not None:
            over = [r["조합"] for r in rows if r["나트륨"] > max_sodium + 1e-9]
            desc += f". 빨간 점선은 나트륨 상한 {max_sodium}mg" + (f", 상한을 넘는 조합: {', '.join(over)}" if over else ", 모든 조합이 상한 이하")
        out = {"description": desc, "rows": rows, "max_sodium": max_sodium, "chart": chart}
        if conv:
            out["기준 환산"] = conv
        return out
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
