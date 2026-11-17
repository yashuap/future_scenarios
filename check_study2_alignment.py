import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix
from scipy import stats

from common import *


def exclusions():
    print("\n=== Exclusions ===")
    raw = load_study2_raw()
    flags = study2_exclusion_flags(raw)
    started = ~flags["incomplete"]
    f = flags[started]
    print(f"Recruited (rows with a condition): {started.sum()} (paper: 1,053)")
    print(f"Excluded: {f.any(axis=1).sum()} (paper: 29)  breakdown: {f.sum().to_dict()}")
    print(f"Retained rows with missing reCAPTCHA (kept): {raw.loc[started, 'Q_RecaptchaScore'].isna().sum()}")
    df = load_study2()
    print(f"Final N = {len(df)} (paper: 1,024)")
    print(df["condition"].value_counts().to_string())
    print("(paper: 330 PFM, 348 FV, 346 Control)")
    return df


def demographics(df):
    print("\n=== Demographics ===")
    print(f"Age M = {df['Age'].mean():.2f}, SD = {df['Age'].std():.2f} (paper: 45.49, 16.21)")
    print("Gender %:\n" + (df["Gender"].value_counts(normalize=True) * 100).round(1).to_string())
    print("(paper: 50.9 women, 48.1 men, 0.8 nonbinary, 0.1 prefer not)")
    print("Education %:\n" + (df["Education 2"].value_counts(normalize=True) * 100).round(1).to_string())
    print("(paper: 70.1 13-16 yrs, 14.6 7-12 yrs, 15.0 >17 yrs)")
    print("Party %:\n" + (df["party"].value_counts(normalize=True) * 100).round(1).to_string())
    print("(paper: 40.5 Dem, 33.5 Rep, 25.9 other)")


def pretest_and_preferences(df):
    print("\n=== PreTest implied futures and preferred futures ===")
    d = df.dropna(subset=["party", "implied_pre"])
    tab = pd.crosstab(d["party"], d["implied_pre"])
    chi2, p, dof, _ = stats.chi2_contingency(tab)
    v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
    print(f"chi2({dof}, N = {tab.values.sum()}) = {chi2:.2f}, p = {p:.2g}, V = {v:.2f}  (paper: chi2(6, N = 1,023) = 215.57, V = .32)")

    print("\nImplied future at PreTest, % within party:")
    print((pd.crosstab(d["party"], d["implied_pre"], normalize="index") * 100).round(1).to_string())
    print("(paper: Dem 51.6 Degrowth, 34.0 Abundance; Rep 42.0 Status Quo, 11.7 Abundance)")
    print("\nPreferred future, % within party:")
    print((pd.crosstab(df["party"], df["preferred"], normalize="index") * 100).round(1).to_string())
    print("(paper: Abundance 73.5 Dem, 62.1 Rep)")

    mm = df.dropna(subset=["preferred"])
    by_party = mm.groupby("party")["mismatch"].mean() * 100
    print(f"\nMismatch %: overall {100 * mm['mismatch'].mean():.1f}, Dem {by_party['Democrat']:.1f}, Rep {by_party['Republican']:.1f}"
          "  (paper: 64.5, 55.2, 73.5)")
    print("\nPreTest profile means by party:")
    print(df.groupby("party")[[f"{sc}_pre" for sc in SCENARIOS]].mean().round(3).to_string())


def alignment_by_condition(df):
    print("\n=== Alignment change by condition (Figure 1A) ===")
    d = df.dropna(subset=["align_delta"]).copy()
    for cond in CONDITIONS:
        x = d.loc[d["condition"] == cond, "align_delta"]
        t = stats.ttest_1samp(x, 0)
        ci = t.confidence_interval()
        print(f"{cond:<20} M = {x.mean():.2f}, CI [{ci.low:.2f}, {ci.high:.2f}], p = {t.pvalue:.3g}")
    print("(paper: Control 0.03 [-0.02, 0.09] p = .191; FV 0.23 [0.15, 0.30]; PFM 0.45 [0.35, 0.54])")

    for ref, paper in [("Control", "0.41, 0.06, [0.31, 0.52]"), ("FutureVisualization", "0.22, 0.06, [0.10, 0.34]")]:
        term = f"C(condition, Treatment('{ref}'))[T.PolicyFutureMapping]"
        for cov in ["HC3", "nonrobust"]:
            m = smf.ols(f"align_delta ~ C(condition, Treatment('{ref}'))", d).fit(cov_type=cov)
            lo, hi = m.conf_int().loc[term]
            print(f"PFM vs {ref} ({cov}): B = {m.params[term]:.2f}, SE = {m.bse[term]:.3f}, CI [{lo:.2f}, {hi:.2f}]  (paper: {paper})")

    means = d.groupby("condition")["align_delta"].mean()
    print(f"PFM/FV ratio of mean changes = {means['PolicyFutureMapping'] / means['FutureVisualization']:.2f}; "
          f"ratio of effects vs Control = {(means['PolicyFutureMapping'] - means['Control']) / (means['FutureVisualization'] - means['Control']):.2f}")
    return d


def pfm_minus_control(m, k):
    grid = pd.DataFrame({"condition": ["PolicyFutureMapping", "Control"], "align_pre": [k, k]})
    X = dmatrix(m.model.data.model_spec, grid, return_type="dataframe")
    contrast = (X.iloc[0] - X.iloc[1]).values
    est = contrast @ m.params.values
    se = np.sqrt(contrast @ m.cov_params().values @ contrast)
    return est, est - 1.96 * se, est + 1.96 * se, 2 * stats.norm.sf(abs(est / se))


def interaction_wald(m):
    terms = [t for t in m.params.index if ":" in t]
    w = m.wald_test(", ".join(f"{t} = 0" for t in terms), scalar=True, use_f=False)
    return float(w.statistic), len(terms), float(w.pvalue)


def initial_alignment_moderation(d):
    print("\n=== Condition x Initial Alignment (OLS, linear initial alignment, HC3) ===")
    m = smf.ols("align_delta ~ C(condition) * align_pre", d).fit(cov_type="HC3")
    chi2, k, p = interaction_wald(m)
    print(f"Wald chi2({k}) = {chi2:.2f}, p = {p:.2g}  (paper: chi2(2) = 69.74)")
    for a in range(4):
        est, lo, hi, p = pfm_minus_control(m, a)
        print(f"PFM - Control at initial alignment {a}: {est:.2f} [{lo:.2f}, {hi:.2f}], p = {p:.3f}")
    print("(paper: 1.17 [0.91, 1.42]; 0.76 [0.61, 0.92]; 0.36 [0.28, 0.45]; -0.04 [-0.14, 0.06], p = .438)")

    print("\nSame model with initial alignment as a factor:")
    m_cat = smf.ols("align_delta ~ C(condition) * C(align_pre)", d).fit(cov_type="HC3")
    chi2, k, p = interaction_wald(m_cat)
    print(f"Wald chi2({k}) = {chi2:.2f}, p = {p:.2g}")
    for a in range(4):
        est, lo, hi, p = pfm_minus_control(m_cat, a)
        print(f"PFM - Control at initial alignment {a}: {est:.2f} [{lo:.2f}, {hi:.2f}], p = {p:.3f}")

    print("\nRaw mean change (and n) by initial alignment x condition:")
    print(d.pivot_table(index="align_pre", columns="condition", values="align_delta", aggfunc=["mean", "count"]).round(3).to_string())
    print("Note: change is bounded (0 can't fall, 3 can't rise), so part of this interaction is floor/ceiling.")


def party_moderation(d):
    print("\n=== Condition x Political Affiliation (Figure 1B) ===")
    dp = d.dropna(subset=["party"])
    m = smf.ols("align_delta ~ C(condition) * C(party)", dp).fit(cov_type="HC3")
    terms = [t for t in m.params.index if ":" in t]
    w = m.wald_test(", ".join(f"{t} = 0" for t in terms), scalar=True, use_f=True)
    print(f"HC3: F({int(w.df_num)}, {int(w.df_denom)}) = {float(w.statistic):.2f}, p = {float(w.pvalue):.3f}  (paper: F(4, 1014) = 0.40, p = .810)")
    classical = sm.stats.anova_lm(smf.ols("align_delta ~ C(condition) * C(party)", dp).fit(), typ=3).loc["C(condition):C(party)"]
    print(f"Classical type-III ANOVA: F = {classical['F']:.2f}, p = {classical['PR(>F)']:.3f}")
    print("\nMean change by party x condition:")
    print(dp[dp["party"] != "Other"].pivot_table(index="party", columns="condition", values="align_delta").round(2).to_string())
    print("(paper: Dem -0.02, 0.20, 0.36; Rep 0.04, 0.25, 0.53)")


def duplicate_sensitivity(d):
    print("\n=== Sensitivity: drop repeated Prolific IDs ===")
    dup = d["PROLIFIC_PID"].notna() & d["PROLIFIC_PID"].duplicated(keep=False)
    clean = d[~dup]
    print(f"Dropping {dup.sum()} rows ({d.loc[dup, 'PROLIFIC_PID'].nunique()} IDs)")
    for ref in ["Control", "FutureVisualization"]:
        term = f"C(condition, Treatment('{ref}'))[T.PolicyFutureMapping]"
        m = smf.ols(f"align_delta ~ C(condition, Treatment('{ref}'))", clean).fit(cov_type="HC3")
        lo, hi = m.conf_int().loc[term]
        print(f"PFM vs {ref}: B = {m.params[term]:.3f} [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    df = exclusions()
    demographics(df)
    pretest_and_preferences(df)
    d = alignment_by_condition(df)
    initial_alignment_moderation(d)
    party_moderation(d)
    duplicate_sensitivity(d)
