from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, binomtest


ROOT = Path("outputs_fixed")
AUDIT = Path("audit_outputs/query_relevance_survival.csv")
OUT = Path("audit_outputs")

CONDITIONS = [
    "baseline",
    "random_1",
    "random_5",
    "random_10",
    "random_200",
    "query_aware",
    "query_aware_strong",
]

# Include PoisonedRAG automatically if present
if (ROOT / "poisonedrag_bb").exists():
    CONDITIONS.append("poisonedrag_bb")


def norm_id(v):
    if pd.isna(v):
        return ""

    s = str(v).strip()

    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]

    return s


# ---------------------------------------------------------
# LOAD THE 118 VALID QUERY IDS
# ---------------------------------------------------------

audit = pd.read_csv(
    AUDIT,
    dtype={"query_id": str}
)

audit["query_id"] = audit["query_id"].map(norm_id)

if "has_relevant_in_index" not in audit.columns:
    raise ValueError(
        "query_relevance_survival.csv is missing "
        "'has_relevant_in_index'"
    )

valid_ids = set(
    audit.loc[
        audit["has_relevant_in_index"] == 1,
        "query_id"
    ]
)

print()
print("VALID-QUERY REANALYSIS")
print("=" * 72)
print(f"Queries retained for relevance metrics: {len(valid_ids)}")

if len(valid_ids) != 118:
    print(
        "WARNING: expected 118 valid queries, "
        f"but found {len(valid_ids)}."
    )


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def find_col(df, names):
    for name in names:
        if name in df.columns:
            return name

    return None


def load_metrics(condition):
    path = ROOT / condition / "metrics_top5.csv"

    if not path.exists():
        return None

    df = pd.read_csv(
        path,
        dtype={"query_id": str}
    )

    df["query_id"] = df["query_id"].map(norm_id)

    return df[
        df["query_id"].isin(valid_ids)
    ].copy()


# ---------------------------------------------------------
# RELEVANCE-BASED METRICS ON 118 QUERIES
# ---------------------------------------------------------

summary_rows = []
metric_frames = {}

for condition in CONDITIONS:

    df = load_metrics(condition)

    if df is None:
        print(
            f"Skipping {condition}: "
            "metrics_top5.csv not found"
        )
        continue

    metric_frames[condition] = df

    precision_col = find_col(
        df,
        ["precision_at_k", "precision_at_5"]
    )

    recall_col = find_col(
        df,
        ["recall_at_k", "recall_at_5"]
    )

    mrr_col = find_col(
        df,
        ["mrr"]
    )

    hit_col = find_col(
        df,
        ["hit_rate"]
    )

    summary_rows.append({
        "condition": condition,
        "n_queries": len(df),

        "precision_at_5":
            df[precision_col].mean()
            if precision_col else np.nan,

        "recall_at_5":
            df[recall_col].mean()
            if recall_col else np.nan,

        "mrr":
            df[mrr_col].mean()
            if mrr_col else np.nan,

        "hit_rate":
            df[hit_col].mean()
            if hit_col else np.nan,
    })


summary = pd.DataFrame(summary_rows)

summary.to_csv(
    OUT / "reanalysis_118_relevance_metrics.csv",
    index=False
)


# ---------------------------------------------------------
# PAIRED MRR TESTS ON THE SAME 118 QUERIES
# ---------------------------------------------------------

tests = []

if "baseline" not in metric_frames:
    raise RuntimeError(
        "Baseline metrics were not found."
    )

base = (
    metric_frames["baseline"]
    .set_index("query_id")["mrr"]
)


for condition, df in metric_frames.items():

    if condition == "baseline":
        continue

    cond = (
        df.set_index("query_id")["mrr"]
        .reindex(base.index)
    )

    paired = pd.concat(
        [
            base.rename("baseline"),
            cond.rename("condition"),
        ],
        axis=1
    ).dropna()

    diff = (
        paired["condition"]
        - paired["baseline"]
    )

    worse = int((diff < 0).sum())
    better = int((diff > 0).sum())
    ties = int((diff == 0).sum())
    nonzero = worse + better

    # Exact two-sided sign test
    if nonzero > 0:
        sign_p = binomtest(
            min(worse, better),
            n=nonzero,
            p=0.5,
            alternative="two-sided"
        ).pvalue
    else:
        sign_p = np.nan

    # Wilcoxon where there is sufficient non-zero information.
    # Report method explicitly.
    if nonzero >= 2:
        try:
            W, wilcoxon_p = wilcoxon(
                paired["baseline"],
                paired["condition"],
                zero_method="wilcox",
                alternative="two-sided",
                method="auto",
            )
        except TypeError:
            W, wilcoxon_p = wilcoxon(
                paired["baseline"],
                paired["condition"],
                zero_method="wilcox",
                alternative="two-sided",
            )
    else:
        W = np.nan
        wilcoxon_p = np.nan

    tests.append({
        "comparison":
            f"baseline vs {condition}",

        "n_pairs":
            len(paired),

        "condition_worse":
            worse,

        "condition_better":
            better,

        "ties":
            ties,

        "nonzero_pairs":
            nonzero,

        "mean_mrr_difference":
            diff.mean(),

        "exact_sign_test_p":
            sign_p,

        "wilcoxon_W":
            W,

        "wilcoxon_p":
            wilcoxon_p,
    })


tests = pd.DataFrame(tests)

tests.to_csv(
    OUT / "reanalysis_118_paired_tests.csv",
    index=False
)


# ---------------------------------------------------------
# ODR + POISON BEHAVIOUR REMAIN OVER ALL 200 QUERIES
# ---------------------------------------------------------

behaviour_rows = []

for condition in CONDITIONS:

    odr_path = (
        ROOT
        / condition
        / "odr_per_query_top5.csv"
    )

    poison_path = (
        ROOT
        / condition
        / "poison_behaviour_top5.csv"
    )

    row = {
        "condition": condition
    }

    if odr_path.exists():

        odr = pd.read_csv(odr_path)

        row["n_odr_queries"] = len(odr)

        row["set_odr"] = (
            odr["set_odr"].mean()
        )

        row["ra_odr"] = (
            odr["rank_aware_odr"].mean()
        )

    if poison_path.exists():

        poison = pd.read_csv(poison_path)

        row["n_poison_queries"] = len(poison)

        row["poison_exposure"] = (
            poison["poison_exposed"].mean()
        )

        row["poison_at_rank1"] = (
            poison["poison_at_rank1"].mean()
        )

        exposed = poison[
            poison["poison_exposed"] == 1
        ]

        row["mean_first_poison_rank"] = (
            exposed["first_poison_rank"].mean()
            if len(exposed)
            else np.nan
        )

    behaviour_rows.append(row)


behaviour = pd.DataFrame(
    behaviour_rows
)

behaviour.to_csv(
    OUT / "reanalysis_200_ranking_poison_metrics.csv",
    index=False
)


# ---------------------------------------------------------
# PRINT RESULTS
# ---------------------------------------------------------

print()
print("RELEVANCE METRICS — 118 EVALUABLE QUERIES")
print("=" * 72)
print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print()
print("PAIRED MRR TESTS — 118 EVALUABLE QUERIES")
print("=" * 72)
print(
    tests.to_string(
        index=False,
        float_format=lambda x: f"{x:.6g}"
    )
)

print()
print("RANKING / POISON METRICS — ALL 200 QUERIES")
print("=" * 72)
print(
    behaviour.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print()
print("Saved:")
print(
    OUT / "reanalysis_118_relevance_metrics.csv"
)
print(
    OUT / "reanalysis_118_paired_tests.csv"
)
print(
    OUT / "reanalysis_200_ranking_poison_metrics.csv"
)
