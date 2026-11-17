import matplotlib.pyplot as plt
from scipy import stats

from common import *

LABELS = {"Control": "Pure control", "FutureVisualization": "Future visualization", "PolicyFutureMapping": "Policy–Future Mapping"}
PARTY_COLORS = {"Democrat": "#22577A", "Republican": "#902D41"}
CONDITION_COLORS = {"Control": "#808080", "FutureVisualization": "#1CCAA1", "PolicyFutureMapping": "#D6BEF1"}
SCENARIO_ORDER = ["Petrostate", "StatusQuo", "Abundance", "Degrowth"]


def mean_ci(x):
    x = pd.Series(x).dropna()
    ci = stats.ttest_1samp(x, 0).confidence_interval()
    return x.mean(), ci.low, ci.high


def point_with_ci(ax, x, values, color):
    m, lo, hi = mean_ci(values)
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="o", color=color, capsize=4)
    ax.annotate(f"{m:.2f}", (x, hi), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8, color=color)


def figure1(df):
    fig, (ax_all, ax_party) = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for i, cond in enumerate(CONDITIONS):
        point_with_ci(ax_all, i, df.loc[df["condition"] == cond, "align_delta"], "black")
        for party, shift in [("Democrat", -0.1), ("Republican", 0.1)]:
            sub = df[(df["condition"] == cond) & (df["party"] == party)]
            point_with_ci(ax_party, i + shift, sub["align_delta"], PARTY_COLORS[party])
    for party, color in PARTY_COLORS.items():
        ax_party.plot([], [], "o", color=color, label=party + "s")
    ax_party.legend(frameon=False, loc="upper left")
    for ax, title in [(ax_all, "A. Overall"), (ax_party, "B. By political affiliation")]:
        ax.set_title(title)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xticks(range(3), [LABELS[c] for c in CONDITIONS], fontsize=8)
        ax.set_xlim(-0.5, 2.5)
    ax_all.set_ylabel("Change in policy–future alignment\n(number of aligned policies)")
    fig.tight_layout()
    fig.savefig("figure1.png", dpi=300)


def figure2(df):
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.25
    for j, cond in enumerate(CONDITIONS):
        g = df[df["condition"] == cond]
        changes = [mean_ci(100 * ((g["implied_post"] == sc).astype(int) - (g["implied_pre"] == sc).astype(int))) for sc in SCENARIO_ORDER]
        means = np.array([c[0] for c in changes])
        errors = np.array([[c[0] - c[1] for c in changes], [c[2] - c[0] for c in changes]])
        ax.bar(np.arange(4) + (j - 1) * width, means, width, yerr=errors, capsize=3, color=CONDITION_COLORS[cond], label=LABELS[cond])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(4), ["Petrostate", "Status Quo", "Abundance", "Degrowth"])
    ax.set_ylabel("Change from PreTest to PostTest (percentage points)")
    ax.set_title("Change in policy-implied societal futures")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig("figure2.png", dpi=300)


if __name__ == "__main__":
    df = load_study2()
    figure1(df)
    figure2(df)
