"""data_loader 테스트 (AGENTS.md 3장 · 단계 ①).

기대값은 원본 CSV를 따로 읽어 Pandas로 다시 계산한 값과 비교한다.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data_loader as dl  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(ROOT / "data" / "COOKRCP01.csv")


@pytest.fixture(scope="module")
def df():
    return dl.load_recipes()


def test_row_count_and_unique_id(df):
    assert len(df) == 1156
    assert df["id"].is_unique


def _rules_from_raw(raw):
    """원본 CSV에서 이상치 규칙 세 가지를 따로 계산한다 (SPEC.md 4장)."""
    calc = raw.INFO_CAR * 4 + raw.INFO_PRO * 4 + raw.INFO_FAT * 9
    ratio = calc / raw.INFO_ENG
    parts = raw.RCP_PARTS_DTLS.fillna("")
    salty = parts.str.contains("소금|간장|된장|고추장|쌈장|김치|묵은지|젓")
    return {
        "열량 불일치": set(raw.loc[(raw.INFO_ENG == 0) | (ratio > 3) | (ratio < 1 / 3), "RCP_SEQ"]),
        "단백질 열량 초과": set(raw.loc[raw.INFO_PRO * 4 > raw.INFO_ENG, "RCP_SEQ"]),
        "짠 재료인데 나트륨 낮음": set(raw.loc[salty & (raw.INFO_NA < 50), "RCP_SEQ"]),
        "단백질 과다": set(raw.loc[raw.INFO_PRO > 100, "RCP_SEQ"]),
    }


def test_suspect_matches_separate_calculation(df, raw):
    rules = _rules_from_raw(raw)
    assert {k: len(v) for k, v in rules.items()} == {"열량 불일치": 65, "단백질 열량 초과": 9,
                                                     "짠 재료인데 나트륨 낮음": 110, "단백질 과다": 5}
    expected = set().union(*rules.values())
    assert set(df.index[df["suspect"]]) == expected
    assert len(expected) == 174
    for name, ids in rules.items():
        assert all(name in df.loc[i, "suspect_reason"] for i in ids)
    assert (df.loc[~df["suspect"], "suspect_reason"] == "").all()


def test_new_rules_catch_known_examples(df):
    # 단백질 열량 초과: 계란숙샐러드 #321(96.2kcal, 단백질 53.9g), 돼지머리수육맑은전골 #417
    assert df.loc[321, "suspect_reason"] == "단백질 열량 초과"
    assert "단백질 열량 초과" in df.loc[417, "suspect_reason"]
    # 짠 재료인데 나트륨 낮음: 묵은지비프롤 #1072(1.9mg), 마늘 불고기 덮밥 #1060(3.1mg)
    assert df.loc[1072, "suspect_reason"] == "짠 재료인데 나트륨 낮음"
    assert df.loc[1060, "suspect"]
    # 단백질 과다: 둥지튀김 #505(단백질 242.2g)는 앞의 세 규칙에는 걸리지 않는다
    assert df.loc[505, "suspect_reason"] == "단백질 과다"


def test_known_outlier_is_flagged(df):
    # SPEC.md 4장의 예: 버섯 리조또 #919(단백질 807g). 같은 이름의 #788은 정상값이라 표시되면 안 된다
    assert df.loc[919, "protein"] == 807 and df.loc[919, "suspect"]
    assert df.loc[788, "name"] == df.loc[919, "name"] and not df.loc[788, "suspect"]


def test_usable_excludes_suspect(df):
    ok = dl.usable(df)
    assert len(ok) == 1156 - 174
    assert not ok["suspect"].any()


def test_trailing_letter_typos_removed(df, raw):
    pattern = r"(?<=[.가-힣])\s*[a-z]\s*$"
    before = sum(raw[c].dropna().astype(str).str.contains(pattern).sum() for c in dl.STEP_COLUMNS)
    assert before == 17
    after = [t for steps in df["steps"] for _, t in steps if re.search(pattern, t)]
    assert after == []


def test_first_recipe_typo_example(df):
    # 레시피 #28 1단계 원문: "1. 손질된 새우를 끓는 물에 데쳐 건진다.a"
    n, text = df.loc[28, "steps"][0]
    assert n == 1
    assert text == "손질된 새우를 끓는 물에 데쳐 건진다."


def test_steps_have_no_number_prefix_or_line_break(df):
    texts = [t for steps in df["steps"] for _, t in steps]
    assert texts
    # 「3. 」 같은 앞 번호(점 뒤 공백)가 없어야 한다. 「0.5cm」처럼 소수로 시작하는 문장은 정상
    assert not any(re.match(r"^\d+\.\s", t) for t in texts)
    assert not any("\n" in t or "\r" in t for t in texts)


def test_steps_keep_original_manual_number(df):
    # #33은 MANUAL01이 비어 있고 MANUAL02부터 시작한다
    assert [n for n, _ in df.loc[33, "steps"]] == [2, 3, 5]
    # #2980은 조리 순서가 하나도 없다
    assert df.loc[2980, "steps"] == []


def test_step_count_matches_nonempty_cells(df, raw):
    expected = int(raw[dl.STEP_COLUMNS].notna().sum().sum())
    assert sum(len(s) for s in df["steps"]) == expected


def test_missing_values_filled(df, raw):
    assert df["ingredients"].notna().all() and df["na_tip"].notna().all()
    assert int((~df["has_ingredients"]).sum()) == int(raw.RCP_PARTS_DTLS.isna().sum()) == 3


def test_duplicate_names_get_unique_labels(df):
    dups = df[df["dup_name"]]
    assert dups["name"].nunique() == 7
    assert len(dups) == 14
    assert df["label"].is_unique


def test_summary_and_categories(df):
    s = dl.data_summary(df)
    assert s["total"] == 1156 and s["suspect"] == 174 and s["usable"] == 982
    assert sum(s["by_category"].values()) == 982
    assert s["suspect_by_rule"] == {"짠 재료인데 나트륨 낮음": 110, "열량 불일치": 65, "단백질 열량 초과": 9,
                                    "단백질 과다": 5}
    assert dl.categories(df) == {"반찬", "일품", "후식", "밥", "국&찌개", "기타"}


def test_clean_step_examples():
    assert dl.clean_step("2. 물을 부어\r\n5~7분 정도 삶는다.a") == "물을 부어 5~7분 정도 삶는다."
    assert dl.clean_step("3. 크기는 5cm") == "크기는 5cm"  # 단위 영문자는 지우지 않는다
    assert dl.clean_step("6. 0.5cm 두께로 썬다.") == "0.5cm 두께로 썬다."  # 번호만 지우고 소수는 남김
    assert dl.clean_step("0.5cm 두께로 썬다.") == "0.5cm 두께로 썬다."  # 번호가 없으면 그대로
