from common import *


def stored_vs_recomputed_scores(df, study):
    for wave, suffix in [("pre", ""), ("post", "_R2")]:
        recomputed = profile_scores(df[answer_cols(wave)])
        valid = recomputed.notna().all(axis=1)
        for sc in SCENARIOS:
            stored = pd.to_numeric(df[f"{SCORE_PREFIX[sc]}_Score{suffix}"], errors="coerce")
            n_bad = (stored[valid] != recomputed.loc[valid, sc]).sum()
            print(f"{study} {wave}: rows where stored {SCORE_PREFIX[sc]}_Score{suffix} != recomputed: {n_bad}")
        print(f"{study} {wave}: rows where profiles don't sum to 6: {(recomputed[valid].sum(axis=1) != 6).sum()}")


def answer_codes_vs_text(df):
    pre_text = ["QID2", "QID3", "QID4", "QID5", "QID6", "QID7"]
    post_text = ["QID22", "QID23", "QID24", "QID25", "QID26", "QID27"]
    for wave, text_cols in [("pre", pre_text), ("post", post_text)]:
        for code_col, text_col in zip(answer_cols(wave), text_cols):
            letter_code = df[text_col].astype(str).str[0].map({"A": 1, "B": 2})
            n_bad = ((letter_code != df[code_col]) & df[code_col].notna()).sum()
            print(f"Study2 {wave}: {code_col} disagrees with {text_col} text: {n_bad}")


def reconstruct_implied_future(df, wave):
    scores = df[[f"{sc}_{wave}" for sc in SCENARIOS]].set_axis(SCENARIOS, axis=1)
    tiebreak_cols = TIEBREAK_PRE if wave == "pre" else TIEBREAK_POST
    implied, ties = [], []
    for i, row in scores.iterrows():
        tt = tie_type(row)
        ties.append(tt)
        if tt == "none":
            implied.append(unique_top(row))
        else:
            implied.append(TIEBREAK_OPTIONS[tt].get(str(df.at[i, tiebreak_cols[tt]])[:1]))
    return pd.Series(implied, index=df.index), pd.Series(ties, index=df.index)


def study1_checks():
    print("\n=== Study 1 ===")
    raw = pd.read_excel(DATA_PATH, sheet_name="Study1")
    stored_vs_recomputed_scores(raw, "Study1")

    df = load_study1()
    scores = df[[f"{sc}_pre" for sc in SCENARIOS]].set_axis(SCENARIOS, axis=1)
    ties = scores.apply(tie_type, axis=1)
    print(f"Stored TieType != recomputed: {(ties != df['TieType']).sum()}")
    top = scores.apply(unique_top, axis=1)
    has_top = top.notna()
    print(f"Unique-max rows where ScenarioAssigned != max profile: {(top[has_top] != df.loc[has_top, 'ScenarioAssigned']).sum()}")
    outside_tie = sum(df.at[i, "ScenarioAssigned"] not in TIEBREAK_OPTIONS[t].values() for i, t in ties.items() if t != "none")
    print(f"Tied rows assigned to a future outside the tie: {outside_tie}")
    print(f"Tied rows (tie-breaker answers not in file, can't verify): {(ties != 'none').sum()}")

    complete = df[answer_cols("pre") + answer_cols("post")].notna().all(axis=1)
    n_changed = (df[answer_cols("pre")].values != df[answer_cols("post")].values).sum(axis=1)
    print(f"Complete rows where stored nchanged != recomputed: {(n_changed != df['nchanged'])[complete].sum()}")
    print(f"Incomplete rows that still have a stored nchanged: {df.loc[~complete, 'nchanged'].notna().sum()}")
    print(f"Missing PreferredScenario: {df['PreferredScenario'].isna().sum()}")
    zero_post = (raw[["A_Score_R2", "D_Score_R2", "P_Score_R2", "SQ_Score_R2"]].sum(axis=1) == 0).sum()
    print(f"Rows where all stored post-test scores are zero: {zero_post}")
    print(f"Empty columns: alignpre={raw['alignpre'].notna().sum()} non-null, match values={raw['match'].unique()}")


def study2_checks():
    print("\n=== Study 2 ===")
    raw = load_study2_raw()
    stored_vs_recomputed_scores(raw.dropna(subset=answer_cols("pre")), "Study2")
    answer_codes_vs_text(raw)
    pref_code = pd.to_numeric(raw["Q125"].astype(str).str[0], errors="coerce")
    print(f"PreferredScenario code != Q125 text: {((pref_code != raw['PreferredScenario']) & raw['PreferredScenario'].notna()).sum()}")

    df = load_study2()
    for wave, stored_future, stored_tie in [("pre", "ScenarioAssigned", "TieType"), ("post", "ScenarioAssigned_R2", "TieType_R2")]:
        implied, ties = reconstruct_implied_future(df, wave)
        print(f"{wave}: stored tie type != recomputed: {(ties != df[stored_tie]).sum()}")
        print(f"{wave}: stored implied future != reconstructed from scores + tie-breaker: {(implied != df[stored_future]).sum()}")

    dup = df[df["PROLIFIC_PID"].notna() & df["PROLIFIC_PID"].duplicated(keep=False)]
    print(f"Prolific IDs appearing more than once: {dup['PROLIFIC_PID'].nunique()} IDs, {len(dup)} rows")
    for pid, conds in dup.groupby("PROLIFIC_PID")["condition"].apply(list).items():
        print(f"  {pid}: {conds}")
    print(f"Excitement_1 answered outside Policy-Future Mapping: {(df['Excitement_1'].notna() & (df['condition'] != 'PolicyFutureMapping')).sum()}")


def supplement_mapping_check():
    print("\n=== Supplement table configurations scored with the data's 3-item scheme ===")
    for sc, config in SUPPLEMENT_CONFIGS.items():
        scores = score_answers(config)
        winners = [k for k, v in scores.items() if v == max(scores.values())]
        print(f"{sc:<11} {scores}  top={winners}")


if __name__ == "__main__":
    study1_checks()
    study2_checks()
    supplement_mapping_check()
