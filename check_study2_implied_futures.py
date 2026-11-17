import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common import *

GEE_KW = dict(family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable())


def to_long(df):
    rows = []
    for _, p in df.iterrows():
        for time, col in [(0, "implied_pre"), (1, "implied_post")]:
            for sc in SCENARIOS:
                rows.append({"pid": p["ResponseId"], "condition": p["condition"], "party": p["party"],
                             "time": time, "scenario": sc, "implied": int(p[col] == sc)})
    long = pd.DataFrame(rows)
    long["condition"] = pd.Categorical(long["condition"], CONDITIONS)
    return long


def term_wald(res, contains):
    terms = [t for t in res.params.index if all(c in t for c in contains) and t.count(":") == len(contains) - 1]
    w = res.wald_test(", ".join(f"{t} = 0" for t in terms), scalar=True)
    return float(w.statistic), len(terms), float(w.pvalue)


def condition_contrasts(res, extra=""):
    name = lambda c: f"time:C(condition)[T.{c}]{extra}"
    out = {}
    for label, plus, minus in [("PFM vs Control", name("PolicyFutureMapping"), None),
                               ("FV vs Control", name("FutureVisualization"), None),
                               ("PFM vs FV", name("PolicyFutureMapping"), name("FutureVisualization"))]:
        v = np.zeros(len(res.params))
        v[res.params.index.get_loc(plus)] = 1
        if minus:
            v[res.params.index.get_loc(minus)] = -1
        b = v @ res.params.values
        se = np.sqrt(v @ res.cov_params().values @ v)
        out[label] = (b, se, b / se, 2 * stats.norm.sf(abs(b / se)))
    holm = multipletests([x[3] for x in out.values()], method="holm")[1]
    return {k: (*v, ph) for (k, v), ph in zip(out.items(), holm)}


def print_contrasts(contrasts):
    for label, (b, se, z, p, ph) in contrasts.items():
        print(f"  {label:<15} b = {b:6.2f}, SE = {se:.2f}, z = {z:6.2f}, p = {p:.3f}, pHolm = {ph:.3f}")


def pp_change(df, cond, sc):
    g = df[df["condition"] == cond]
    diff = (g["implied_post"] == sc).astype(int) - (g["implied_pre"] == sc).astype(int)
    ci = stats.ttest_1samp(diff, 0).confidence_interval()
    return 100 * diff.mean(), 100 * ci.low, 100 * ci.high


def full_model(long):
    print("\n=== Omnibus GEE: implied ~ time * condition * scenario (Abundance reference) ===")
    res = smf.gee("implied ~ time * C(condition) * C(scenario)", groups="pid", data=long, **GEE_KW).fit()
    for label, contains in [("Time x Condition x Scenario", ["time", "C(condition)", "C(scenario)"]),
                            ("Scenario", ["C(scenario)"]),
                            ("Time x Condition", ["time", "C(condition)"])]:
        chi2, k, p = term_wald(res, contains)
        print(f"{label:<28} Wald chi2({k}) = {chi2:.2f}, p = {p:.2g}")
    print("(paper: 24.52 (6), 50.31 (3), 15.93 (2))")
    print("Note: with treatment coding, Scenario and Time x Condition are simple effects at the reference levels, not main effects.")


def by_scenario(df, long):
    print("\n=== Percentage-point change PreTest -> PostTest (Figure 2) ===")
    for sc in SCENARIOS:
        print(f"{sc}:")
        for c in CONDITIONS:
            m, lo, hi = pp_change(df, c, sc)
            print(f"  {c:<20} {m:5.1f} [{lo:5.1f}, {hi:5.1f}]")
    print("(paper, Abundance: Control 1.4; FV 6.6 [2.0, 11.2]; PFM 14.8 [9.3, 20.4])")

    print("\n=== Per-scenario GEE: implied ~ time * condition ===")
    results, pvals = {}, {}
    for sc in SCENARIOS:
        results[sc] = smf.gee("implied ~ time * C(condition)", groups="pid", data=long[long["scenario"] == sc], **GEE_KW).fit()
        chi2, k, pvals[sc] = term_wald(results[sc], ["time", "C(condition)"])
        print(f"{sc:<11} Wald chi2({k}) = {chi2:.2f}, p = {pvals[sc]:.4f}")
    holm = multipletests(list(pvals.values()), method="holm")[1]
    print("pHolm across scenarios: " + ", ".join(f"{sc} {ph:.3f}" for sc, ph in zip(pvals, holm)))
    print("(paper: Abundance 15.93, pHolm .001; Petrostate 9.59, .025; Status Quo 1.57, .455; Degrowth 3.81, .298)")

    for sc in SCENARIOS:
        print(f"\n{sc} pairwise contrasts (log-odds, Holm within 3):")
        print_contrasts(condition_contrasts(results[sc]))
    print("\n(paper, Abundance: PFM vs Control 0.65, 0.16, z = 3.95; PFM vs FV 0.39, 0.19, z = 2.09, p = .036, pHolm = .073)")
    print("(paper, Petrostate: PFM vs Control -0.54, pHolm = .020; FV vs Control -0.51, pHolm = .042; PFM vs FV -0.03, pHolm = .898)")


def party_moderation(df, long):
    print("\n=== GEE: implied ~ time * condition * party (Dem vs Rep, Dem reference) ===")
    dr = long[long["party"].isin(["Democrat", "Republican"])]
    results, pvals = {}, {}
    for sc in SCENARIOS:
        results[sc] = smf.gee("implied ~ time * C(condition) * C(party)", groups="pid", data=dr[dr["scenario"] == sc], **GEE_KW).fit()
        chi2, k, pvals[sc] = term_wald(results[sc], ["time", "C(condition)", "C(party)"])
        print(f"{sc:<11} Wald chi2({k}) = {chi2:.2f}, p = {pvals[sc]:.3f}")
    holm = multipletests(list(pvals.values()), method="holm")[1]
    print("pHolm across scenarios: " + ", ".join(f"{sc} {ph:.3f}" for sc, ph in zip(pvals, holm)))
    print("(paper: Degrowth 12.53, p = .002, pHolm = .008; Abundance 0.03, .983, .983; Petrostate 0.99, .610, 1.000; Status Quo 3.74, .154, .461)")
    print("Note: Holm p-values are monotone, so Abundance (largest raw p) should be 1.000, not .983.")

    print("\nDegrowth: party moderation of each condition contrast (Rep - Dem):")
    print_contrasts(condition_contrasts(results["Degrowth"], extra=":C(party)[T.Republican]"))
    print("(paper: FV vs Control 1.09, 0.34, 3.19, .001, .004; PFM vs Control 0.95, 0.38, 2.47, .013, .027; PFM vs FV -0.14, 0.43, -0.34, .734)")

    print("\nDegrowth pp change by party x condition:")
    for party in ["Democrat", "Republican"]:
        sub = df[df["party"] == party]
        print(f"  {party:<11}" + "  ".join(f"{c}: {pp_change(sub, c, 'Degrowth')[0]:5.1f}" for c in CONDITIONS))


if __name__ == "__main__":
    df = load_study2()
    long = to_long(df)
    full_model(long)
    by_scenario(df, long)
    party_moderation(df, long)
