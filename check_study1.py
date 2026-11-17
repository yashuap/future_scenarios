import statsmodels.formula.api as smf
from scipy import stats

from common import *


def sample(df):
    print("\n=== Sample ===")
    print(f"N = {len(df)} (paper: 3,134 in Methods, 3,135 in abstract)")
    print(f"Total N with Study 2 = {len(df) + len(load_study2())} (paper: 4,309)")
    print(f"Age M = {df['Age'].mean():.2f}, SD = {df['Age'].std():.2f} (paper: 39.25, 13.52)")
    print("Gender %:\n" + (df["Gender"].value_counts(normalize=True) * 100).round(1).to_string())
    print("(paper: 58.3 women, 41.1 men, 0.3 nonbinary, 0.3 prefer not)")
    print("Education %:\n" + (df["Education 2"].value_counts(normalize=True) * 100).round(1).to_string())
    print("(paper: 70.9 13-16 yrs, 15.2 7-12 yrs, 13.5 >17 yrs)")
    print("Party %:\n" + (df["party"].value_counts(normalize=True) * 100).round(1).to_string())
    print("(paper: 49.0 Dem, 20.1 Rep, 30.8 other)")


def preferred_future_by_party(df):
    print("\n=== Preferred future by party, % (not in paper) ===")
    print(pd.crosstab(df["party"], df["preferred"], normalize="index").mul(100).round(1).to_string())
    print("If code 1 = Petrostate (as in Study 2), ~28% of Democrats preferred Petrostate. Worth confirming the coding.")


def mismatch_and_updating(df):
    print("\n=== Results Study 1 ===")
    with_pref = df.dropna(subset=["preferred"])
    print(f"% mismatched at PreTest = {100 * (with_pref['mismatch'] == 1).mean():.1f} (paper: 53.8)")

    d = df.dropna(subset=["preferred", "align_delta"]).copy()
    changed = d.groupby("mismatch")["nchanged"].mean()
    print(f"Policies changed: mismatched = {changed[1.0]:.2f}, matched = {changed[0.0]:.2f} (paper: 1.07, 0.46)")

    m = smf.ols("nchanged ~ mismatch", d).fit()
    lo, hi = m.conf_int().loc["mismatch"]
    print(f"nchanged ~ mismatch: B = {m.params['mismatch']:.3f}, SE = {m.bse['mismatch']:.3f}, CI [{lo:.3f}, {hi:.3f}]"
          "  (paper: 0.607, 0.037, [0.534, 0.681])")

    mism = d[d["mismatch"] == 1]
    t = stats.ttest_1samp(mism["align_delta"], 0)
    print(f"Alignment change among mismatched: M = {mism['align_delta'].mean():.3f}, t({len(mism) - 1}) = {t.statistic:.2f}"
          "  (paper: 0.290, t(1683) = 15.79)")

    full = smf.ols("align_delta ~ mismatch + align_pre + C(party) + C(preferred)", d).fit()
    lo, hi = full.conf_int().loc["mismatch"]
    print(f"align_delta ~ mismatch + controls: B = {full.params['mismatch']:.3f}, SE = {full.bse['mismatch']:.3f}, CI [{lo:.3f}, {hi:.3f}]"
          "  (paper: 0.150, 0.035, [0.083, 0.218])")

    up, down = (mism["align_delta"] > 0).mean() * 100, (mism["align_delta"] < 0).mean() * 100
    print(f"Mismatched: {up:.1f}% increased alignment, {down:.1f}% decreased, {100 - up - down:.1f}% unchanged")


def profile_changes_by_party(df):
    print("\n=== Pre -> Post profile means by party (not reported numerically) ===")
    rows = [(party, sc, g[f"{sc}_pre"].mean(), g[f"{sc}_post"].mean()) for party, g in df.groupby("party") for sc in SCENARIOS]
    print(pd.DataFrame(rows, columns=["party", "profile", "pre", "post"]).assign(delta=lambda x: x.post - x.pre).round(3).to_string(index=False))

    print("\n=== GEE: PreTest profile score ~ profile * party ===")
    long = df.melt(id_vars=["ResponseId", "party"], value_vars=[f"{sc}_pre" for sc in SCENARIOS], var_name="profile", value_name="score")
    gee = smf.gee("score ~ C(profile) * C(party)", groups="ResponseId", data=long.dropna()).fit()
    print(gee.wald_test_terms(scalar=True).summary_frame().round(4).to_string())
    print("Note: profiles sum to 6 within each person, so these terms are compositional.")


if __name__ == "__main__":
    df = load_study1()
    sample(df)
    preferred_future_by_party(df)
    mismatch_and_updating(df)
    profile_changes_by_party(df)
