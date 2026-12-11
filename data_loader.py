"""레시피 CSV(COOKRCP01) 로드 · 전처리 · 이상치 표시.

SPEC.md 4장 「정형 데이터」를 따른다. 숫자 계산은 모두 Pandas · NumPy로 한다.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent / "data" / "COOKRCP01.csv"

# 조리 순서로 쓰는 열. MANUAL07~20은 전부 결측이라 쓰지 않는다.
STEP_COLUMNS = [f"MANUAL{i:02d}" for i in range(1, 7)]

# 원본 열 → 앱에서 쓰는 열 이름
RENAME = {
    "RCP_SEQ": "id",
    "RCP_NM": "name",
    "RCP_PAT2": "category",
    "RCP_WAY2": "method",
    "INFO_ENG": "kcal",
    "INFO_CAR": "carb",
    "INFO_PRO": "protein",
    "INFO_FAT": "fat",
    "INFO_NA": "sodium",
    "RCP_PARTS_DTLS": "ingredients",
    "RCP_NA_TIP": "na_tip",
}

# 이상치 기준 (SPEC.md 4장)
# ① 3대 영양소 환산 열량이 표시 열량의 SUSPECT_RATIO배 초과 또는 1/SUSPECT_RATIO 미만, 또는 열량 0
SUSPECT_RATIO = 3.0
# ② 단백질만으로 낸 열량(단백질×4)이 표시 열량보다 큼 — 물리적으로 불가능
# ③ 짠 재료가 들어가는데 나트륨이 LOW_SODIUM_MG 미만 — 나트륨 값이 잘못 적힌 것으로 봄
SALTY_KEYWORDS = ["소금", "간장", "된장", "고추장", "쌈장", "김치", "묵은지", "젓"]
LOW_SODIUM_MG = 50.0
# ④ 한 그릇 단백질이 MAX_PROTEIN_G를 넘음 — 1인분으로 비현실적인 값
MAX_PROTEIN_G = 100.0

# 조리 순서 끝에 붙은 영문자 오타(예: "…건진다.a"). 마침표 · 한글 뒤에 붙은 소문자 한 글자만 지운다.
_TRAILING_TYPO = re.compile(r"(?<=[.가-힣])\s*[a-z]$")
# 앞 번호 "3. " — 소수(0.5cm)의 "0."은 번호가 아니므로 점 뒤에 숫자가 오면 지우지 않는다
_STEP_NUMBER = re.compile(r"^\s*\d+\.(?!\d)\s*")
_LINE_BREAK = re.compile(r"\s*\r?\n\s*")


def clean_step(text: str) -> str:
    """조리 순서 한 칸을 정리한다.

    입력: 원본 MANUAL 칸 문자열 (예: "1. 손질된 새우를 …\\r\\n데쳐 건진다.a")
    출력: 앞 번호 · 줄바꿈 · 끝 영문자 오타를 지운 문자열 (예: "손질된 새우를 … 데쳐 건진다.")
    """
    t = _LINE_BREAK.sub(" ", str(text)).strip()
    t = _STEP_NUMBER.sub("", t)
    t = _TRAILING_TYPO.sub("", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def suspect_reasons(df: pd.DataFrame) -> pd.Series:
    """영양정보가 의심되는 이유를 행마다 돌려준다. 정상 행은 빈 문자열.

    입력: kcal · carb · protein · fat · sodium · ingredients 열이 있는 표
    출력: str Series. 해당하는 규칙 이름을 「, 」로 이어 붙인 값
          - "열량 불일치": 열량 0, 또는 (탄수화물×4 + 단백질×4 + 지방×9)가 표시 열량의 3배 초과 · 1/3 미만
          - "단백질 열량 초과": 단백질×4 > 표시 열량
          - "짠 재료인데 나트륨 낮음": 재료에 SALTY_KEYWORDS가 있는데 나트륨 < 50mg
          - "단백질 과다": 단백질 > 100g
    """
    calc = df["carb"] * 4 + df["protein"] * 4 + df["fat"] * 9
    ratio = calc / df["kcal"].replace(0, np.nan)
    rules = {
        "열량 불일치": (df["kcal"] == 0) | (ratio > SUSPECT_RATIO) | (ratio < 1 / SUSPECT_RATIO),
        "단백질 열량 초과": df["protein"] * 4 > df["kcal"],
        "짠 재료인데 나트륨 낮음": df["ingredients"].str.contains("|".join(SALTY_KEYWORDS)) & (df["sodium"] < LOW_SODIUM_MG),
        "단백질 과다": df["protein"] > MAX_PROTEIN_G,
    }
    out = pd.Series("", index=df.index)
    for name, mask in rules.items():
        out = out.where(~mask, out.where(out == "", out + ", ") + name)
    return out


def flag_suspect(df: pd.DataFrame) -> pd.Series:
    """영양정보가 의심되는 행을 True로 표시한다 (suspect_reasons의 규칙 중 하나라도 해당)."""
    return suspect_reasons(df) != ""


def _steps_of(row: pd.Series) -> list[tuple[int, str]]:
    """한 행의 조리 순서를 (원본 MANUAL 번호, 정리한 문장) 목록으로 만든다. 빈 칸은 건너뛴다."""
    out = []
    for n, col in enumerate(STEP_COLUMNS, start=1):
        v = row[col]
        if isinstance(v, str) and v.strip():
            text = clean_step(v)
            if text:
                out.append((n, text))
    return out


@lru_cache(maxsize=4)
def load_recipes(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """레시피 CSV를 읽어 전처리한 표를 돌려준다.

    입력: CSV 경로 (기본: data/COOKRCP01.csv)
    출력: 열 = id, name, category, method, kcal, carb, protein, fat, sodium,
               ingredients, has_ingredients, steps, na_tip, suspect, suspect_reason, dup_name, label
          - steps: [(MANUAL 번호, 문장), …]. 위치 표시에 원본 번호를 쓰기 위해 번호를 함께 둔다
          - suspect: 이상치(추천 후보에서 제외)
          - dup_name / label: 이름이 같은 레시피를 구분하기 위한 표시 이름 「이름 (#id)」
    """
    raw = pd.read_csv(path, encoding="utf-8")
    df = raw[list(RENAME)].rename(columns=RENAME).copy()

    df["ingredients"] = df["ingredients"].fillna("").astype(str).map(lambda s: _LINE_BREAK.sub(" ", s).strip())
    df["has_ingredients"] = df["ingredients"] != ""
    df["na_tip"] = df["na_tip"].fillna("").astype(str).map(lambda s: _LINE_BREAK.sub(" ", s).strip())
    df["steps"] = raw.apply(_steps_of, axis=1)

    df["suspect_reason"] = suspect_reasons(df)
    df["suspect"] = df["suspect_reason"] != ""
    df["dup_name"] = df["name"].duplicated(keep=False)
    df["label"] = df["name"] + " (#" + df["id"].astype(str) + ")"

    # 인덱스도 id 값이지만 이름은 비워 둔다(열 "id"와 이름이 겹치면 정렬 · 그룹화에서 모호해짐)
    return df.set_index("id", drop=False).rename_axis(None).sort_index()


def usable(df: pd.DataFrame) -> pd.DataFrame:
    """추천 후보로 쓸 수 있는 행(이상치가 아닌 행)만 돌려준다."""
    return df[~df["suspect"]]


def data_summary(df: pd.DataFrame) -> dict:
    """사이드바에 보여 줄 데이터 정보.

    출력: {"total": 전체 건수, "suspect": 이상치 건수, "usable": 후보 건수,
           "suspect_by_rule": {규칙: 건수(한 행이 여러 규칙에 걸리면 각각 셈)}, "by_category": {종류: 후보 건수}}
    """
    ok = usable(df)
    rules = df.loc[df["suspect"], "suspect_reason"].str.split(", ").explode().value_counts()
    return {
        "total": int(len(df)),
        "suspect": int(df["suspect"].sum()),
        "usable": int(len(ok)),
        "suspect_by_rule": {k: int(v) for k, v in rules.items()},
        "by_category": {k: int(v) for k, v in ok["category"].value_counts().items()},
    }


def categories(df: pd.DataFrame) -> set[str]:
    """데이터에 있는 종류(RCP_PAT2) 값. 입력 검사와 optimize_meal 슬롯 이름 검사에 쓴다."""
    return set(df["category"].unique())
