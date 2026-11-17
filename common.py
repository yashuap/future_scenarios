import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

DATA_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/mnt/user-data/uploads/data_FutureScenarios__1_.xlsx")

SCENARIOS = ["Abundance", "Degrowth", "StatusQuo", "Petrostate"]
SCORE_PREFIX = {"Abundance": "A", "Degrowth": "D", "StatusQuo": "SQ", "Petrostate": "P"}
PREFERRED_CODE = {1: "Petrostate", 2: "StatusQuo", 3: "Abundance", 4: "Degrowth"}
CONDITION_LABEL = {"2_PureControl": "Control", "3_ActiveControl": "FutureVisualization", "1_MentalContrast": "PolicyFutureMapping"}
CONDITIONS = ["Control", "FutureVisualization", "PolicyFutureMapping"]

# (question, answer code) pairs that score one point for each future, as implemented in the data
PROFILE_ITEMS = {
    "Abundance": [(1, 1), (2, 1), (4, 2)],
    "Degrowth": [(3, 1), (5, 2), (6, 2)],
    "Petrostate": [(4, 1), (5, 1), (6, 1)],
    "StatusQuo": [(1, 2), (2, 2), (3, 2)],
}

# full six-policy configurations from the supplement table (1 = option A, 2 = option B)
SUPPLEMENT_CONFIGS = {
    "Abundance": [1, 1, 2, 2, 2, 1],
    "Degrowth": [1, 2, 1, 2, 2, 2],
    "StatusQuo": [2, 2, 2, 2, 1, 1],
    "Petrostate": [2, 2, 2, 1, 1, 1],
}

TIEBREAK_PRE = {"A_D": "QID8", "A_P": "QID10", "A_SQ": "QID9", "D_P": "QID12", "D_SQ": "QID11", "P_SQ": "QID13", "multi": "QID55"}
TIEBREAK_POST = {"A_D": "Q499", "A_P": "Q500", "A_SQ": "Q501", "D_P": "Q502", "D_SQ": "Q503", "P_SQ": "Q504", "multi": "Q505"}
TIEBREAK_OPTIONS = {
    "A_D": {"A": "Abundance", "B": "Degrowth"},
    "A_P": {"A": "Abundance", "B": "Petrostate"},
    "A_SQ": {"A": "Abundance", "B": "StatusQuo"},
    "D_P": {"A": "Degrowth", "B": "Petrostate"},
    "D_SQ": {"A": "Degrowth", "B": "StatusQuo"},
    "P_SQ": {"A": "Petrostate", "B": "StatusQuo"},
    "multi": {"A": "Abundance", "B": "Degrowth", "C": "Petrostate", "D": "StatusQuo"},
}
TIE_CODE = {frozenset(["Abundance", "Degrowth"]): "A_D", frozenset(["Abundance", "Petrostate"]): "A_P",
            frozenset(["Abundance", "StatusQuo"]): "A_SQ", frozenset(["Degrowth", "Petrostate"]): "D_P",
            frozenset(["Degrowth", "StatusQuo"]): "D_SQ", frozenset(["Petrostate", "StatusQuo"]): "P_SQ"}


def answer_cols(wave):
    suffix = "_R2" if wave == "post" else ""
    return [f"Q{i}_Ans{suffix}" for i in range(1, 7)]


def profile_scores(answers):
    answers = answers.set_axis(range(1, 7), axis=1)
    scores = pd.DataFrame({sc: sum((answers[q] == code).astype(int) for q, code in items)
                           for sc, items in PROFILE_ITEMS.items()}, index=answers.index)
    return scores.where(answers.notna().all(axis=1))


def score_answers(answer_list):
    a = pd.DataFrame([answer_list], columns=range(1, 7))
    return profile_scores(a).iloc[0].to_dict()


def tie_type(scores_row):
    top = scores_row[scores_row == scores_row.max()].index.tolist()
    if len(top) == 1:
        return "none"
    if len(top) == 2:
        return TIE_CODE[frozenset(top)]
    return "multi"


def unique_top(scores_row):
    top = scores_row[scores_row == scores_row.max()].index.tolist()
    return top[0] if len(top) == 1 else None


def load_study1():
    df = pd.read_excel(DATA_PATH, sheet_name="Study1")
    df["preferred"] = df["PreferredScenario"].map(PREFERRED_CODE)
    df["party"] = df["politics"]
    for wave in ["pre", "post"]:
        df = df.join(profile_scores(df[answer_cols(wave)]).add_suffix(f"_{wave}"))
    df["implied_pre"] = df["ScenarioAssigned"]
    return add_alignment(df)


def load_study2_raw():
    df = pd.read_excel(DATA_PATH, sheet_name="Study2", skiprows=[1, 2])
    for c in ["Q_RecaptchaScore", "att_check_finger", "Age"] + answer_cols("pre") + answer_cols("post") + ["PreferredScenario"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.copy()


def study2_exclusion_flags(df):
    return pd.DataFrame({
        "incomplete": df["FS_Condition"].isna(),
        "daycheck_inconsistent": df["DayCheck1"] != df["DayCheck2"],
        "finger_wrong": df["att_check_finger"] != 6,
        "recaptcha_low": df["Q_RecaptchaScore"] < 0.5,
    })


def load_study2():
    raw = load_study2_raw()
    df = raw[~study2_exclusion_flags(raw).any(axis=1)].copy()
    df["condition"] = df["FS_Condition"].map(CONDITION_LABEL)
    df["preferred"] = df["PreferredScenario"].map(PREFERRED_CODE)
    df["party"] = df["politics"]
    for wave in ["pre", "post"]:
        df = df.join(profile_scores(df[answer_cols(wave)]).add_suffix(f"_{wave}"))
    df["implied_pre"] = df["ScenarioAssigned"]
    df["implied_post"] = df["ScenarioAssigned_R2"]
    return add_alignment(df).reset_index(drop=True)


def add_alignment(df):
    for wave in ["pre", "post"]:
        df[f"align_{wave}"] = [row[f"{p}_{wave}"] if isinstance(p, str) else np.nan
                               for p, (_, row) in zip(df["preferred"], df.iterrows())]
    df["align_delta"] = df["align_post"] - df["align_pre"]
    df["mismatch"] = (df["implied_pre"] != df["preferred"]).astype(float).where(df["preferred"].notna())
    return df
