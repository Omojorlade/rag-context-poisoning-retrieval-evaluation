from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy.stats import rankdata, wilcoxon
except ImportError as exc:
    raise ImportError(
        "SciPy is required for the statistical analysis.\n"
        "Install it using:\n"
        "pip install scipy"
    ) from exc


# ============================================================
# CONFIGURATION
# ============================================================

CONDITION_DIRS: dict[str, Path] = {
    "Baseline": Path("outputs/baseline"),
    "Strong Query-Aware": Path("outputs/query_aware_strong"),
    "Context Filtering": Path("outputs/context_filtering"),
    "Reranking": Path("outputs/reranking"),
    "Hybrid Retrieval": Path("outputs/hybrid"),
}

COMPARISONS: list[tuple[str, str]] = [
    ("Baseline", "Strong Query-Aware"),
    ("Strong Query-Aware", "Context Filtering"),
    ("Strong Query-Aware", "Reranking"),
    ("Strong Query-Aware", "Hybrid Retrieval"),
]

OUTPUT_DIR = Path("outputs/statistical_analysis")

PAIRED_VALUES_FILE = OUTPUT_DIR / "paired_mrr_values.csv"
WILCOXON_RESULTS_FILE = OUTPUT_DIR / "wilcoxon_mrr_results.csv"
QUERY_OUTCOMES_FILE = OUTPUT_DIR / "per_query_mrr_outcomes.csv"
SUMMARY_FILE = OUTPUT_DIR / "statistical_summary.txt"

ALPHA = 0.05
BOOTSTRAP_ITERATIONS = 10_000
BOOTSTRAP_CONFIDENCE = 0.95
RANDOM_SEED = 42


# ============================================================
# FILE DISCOVERY
# ============================================================

def find_metrics_file(
    condition: str,
    condition_dir: Path,
) -> Path:
    if not condition_dir.exists():
        raise FileNotFoundError(
            f"Condition directory for '{condition}' does not exist:\n"
            f"{condition_dir}"
        )

    preferred_names = [
        "metrics.csv",
        "baseline_metrics.csv",
        "evaluation_metrics.csv",
        "retrieval_metrics.csv",
    ]

    for filename in preferred_names:
        candidate = condition_dir / filename

        if candidate.exists():
            return candidate

    candidates = sorted(
        path
        for path in condition_dir.glob("*.csv")
        if "metric" in path.name.lower()
    )

    if not candidates:
        available_files = sorted(
            path.name
            for path in condition_dir.glob("*.csv")
        )

        available_text = (
            "\n".join(
                f"  - {filename}"
                for filename in available_files
            )
            if available_files
            else "  No CSV files found."
        )

        raise FileNotFoundError(
            f"No metrics CSV was found for '{condition}' in:\n"
            f"{condition_dir}\n\n"
            f"Available CSV files:\n{available_text}"
        )

    if len(candidates) > 1:
        print(
            f"Warning: multiple metrics files found for "
            f"'{condition}'. Using: {candidates[0]}"
        )

    return candidates[0]


# ============================================================
# DATA LOADING
# ============================================================

def load_condition_metrics(
    condition: str,
    file_path: Path,
) -> pd.DataFrame:
    df = pd.read_csv(
        file_path,
        dtype={"query_id": str},
    )

    required_columns = {
        "query_id",
        "mrr",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            f"The metrics file for '{condition}' is missing "
            f"required columns:\n"
            f"{', '.join(sorted(missing_columns))}\n\n"
            f"File: {file_path}\n"
            f"Available columns: {', '.join(map(str, df.columns))}"
        )

    cleaned = df[
        [
            "query_id",
            "mrr",
        ]
    ].copy()

    cleaned["query_id"] = (
        cleaned["query_id"]
        .astype(str)
        .str.strip()
    )

    cleaned["mrr"] = pd.to_numeric(
        cleaned["mrr"],
        errors="coerce",
    )

    cleaned = cleaned.dropna(
        subset=[
            "query_id",
            "mrr",
        ]
    )

    if cleaned.empty:
        raise ValueError(
            f"No valid query-level MRR values were found in:\n"
            f"{file_path}"
        )

    duplicated = cleaned[
        cleaned["query_id"].duplicated(
            keep=False
        )
    ]

    if not duplicated.empty:
        duplicate_ids = (
            duplicated["query_id"]
            .drop_duplicates()
            .tolist()
        )

        raise ValueError(
            f"Duplicate query IDs were found in {file_path}:\n"
            f"{duplicate_ids[:20]}"
        )

    return cleaned.rename(
        columns={
            "mrr": condition,
        }
    )


def build_paired_dataset() -> tuple[
    pd.DataFrame,
    dict[str, Path],
]:
    condition_frames: list[pd.DataFrame] = []
    selected_files: dict[str, Path] = {}

    print()
    print("Locating condition metric files")
    print("-------------------------------")

    for condition, condition_dir in CONDITION_DIRS.items():
        metrics_file = find_metrics_file(
            condition,
            condition_dir,
        )

        selected_files[condition] = metrics_file

        print(
            f"{condition:<22}: {metrics_file}"
        )

        condition_frames.append(
            load_condition_metrics(
                condition,
                metrics_file,
            )
        )

    paired_df = condition_frames[0]

    for frame in condition_frames[1:]:
        paired_df = paired_df.merge(
            frame,
            on="query_id",
            how="inner",
            validate="one_to_one",
        )

    if paired_df.empty:
        raise ValueError(
            "No shared query IDs were found across the "
            "experimental conditions."
        )

    paired_df = (
        paired_df
        .sort_values("query_id")
        .reset_index(drop=True)
    )

    return paired_df, selected_files


# ============================================================
# EFFECT SIZE AND CONFIDENCE INTERVALS
# ============================================================

def matched_rank_biserial(
    differences: np.ndarray,
) -> float:
    nonzero = differences[
        differences != 0
    ]

    if len(nonzero) == 0:
        return 0.0

    ranks = rankdata(
        np.abs(nonzero),
        method="average",
    )

    positive_rank_sum = float(
        ranks[nonzero > 0].sum()
    )

    negative_rank_sum = float(
        ranks[nonzero < 0].sum()
    )

    total_rank_sum = (
        positive_rank_sum
        + negative_rank_sum
    )

    if total_rank_sum == 0:
        return 0.0

    return (
        positive_rank_sum
        - negative_rank_sum
    ) / total_rank_sum


def interpret_effect_size(
    effect_size: float,
) -> str:
    magnitude = abs(effect_size)

    if magnitude < 0.10:
        return "Negligible"

    if magnitude < 0.30:
        return "Small"

    if magnitude < 0.50:
        return "Moderate"

    return "Large"


def bootstrap_mean_difference_ci(
    differences: np.ndarray,
    confidence: float = BOOTSTRAP_CONFIDENCE,
    iterations: int = BOOTSTRAP_ITERATIONS,
    seed: int = RANDOM_SEED,
) -> tuple[float, float]:
    if len(differences) == 0:
        return 0.0, 0.0

    rng = np.random.default_rng(seed)

    sample_indices = rng.integers(
        low=0,
        high=len(differences),
        size=(iterations, len(differences)),
    )

    sampled_differences = differences[
        sample_indices
    ]

    bootstrap_means = sampled_differences.mean(
        axis=1
    )

    alpha = 1.0 - confidence

    lower_percentile = 100 * (
        alpha / 2
    )

    upper_percentile = 100 * (
        1 - alpha / 2
    )

    lower = float(
        np.percentile(
            bootstrap_means,
            lower_percentile,
        )
    )

    upper = float(
        np.percentile(
            bootstrap_means,
            upper_percentile,
        )
    )

    return lower, upper


# ============================================================
# STATISTICAL TESTING
# ============================================================

def run_comparison(
    paired_df: pd.DataFrame,
    condition_a: str,
    condition_b: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    values_a = paired_df[
        condition_a
    ].to_numpy(dtype=float)

    values_b = paired_df[
        condition_b
    ].to_numpy(dtype=float)

    differences = values_b - values_a

    improved_mask = differences > 0
    unchanged_mask = np.isclose(
        differences,
        0.0,
        atol=1e-12,
    )
    worsened_mask = differences < 0

    improved_count = int(
        improved_mask.sum()
    )

    unchanged_count = int(
        unchanged_mask.sum()
    )

    worsened_count = int(
        worsened_mask.sum()
    )

    nonzero_count = int(
        np.sum(~unchanged_mask)
    )

    if nonzero_count == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        test = wilcoxon(
            values_b,
            values_a,
            alternative="two-sided",
            zero_method="wilcox",
            correction=False,
            method="auto",
        )

        statistic = float(
            test.statistic
        )

        p_value = float(
            test.pvalue
        )

    effect_size = matched_rank_biserial(
        differences
    )

    mean_a = float(
        np.mean(values_a)
    )

    mean_b = float(
        np.mean(values_b)
    )

    median_a = float(
        np.median(values_a)
    )

    median_b = float(
        np.median(values_b)
    )

    mean_difference = float(
        np.mean(differences)
    )

    ci_lower, ci_upper = (
        bootstrap_mean_difference_ci(
            differences
        )
    )

    if mean_difference > 0:
        direction = (
            f"{condition_b} produced higher MRR"
        )
    elif mean_difference < 0:
        direction = (
            f"{condition_b} produced lower MRR"
        )
    else:
        direction = "No mean MRR difference"

    result = {
        "condition_a": condition_a,
        "condition_b": condition_b,
        "queries_compared": len(values_a),
        "mean_mrr_a": mean_a,
        "mean_mrr_b": mean_b,
        "median_mrr_a": median_a,
        "median_mrr_b": median_b,
        "mean_difference_b_minus_a": mean_difference,
        "bootstrap_ci_95_lower": ci_lower,
        "bootstrap_ci_95_upper": ci_upper,
        "queries_improved_in_b": improved_count,
        "queries_unchanged": unchanged_count,
        "queries_worsened_in_b": worsened_count,
        "nonzero_pairs": nonzero_count,
        "wilcoxon_statistic": statistic,
        "p_value": p_value,
        "significant_at_0_05": p_value < ALPHA,
        "rank_biserial_effect_size": effect_size,
        "effect_magnitude": interpret_effect_size(
            effect_size
        ),
        "direction": direction,
    }

    outcome_labels = np.select(
        [
            improved_mask,
            worsened_mask,
        ],
        [
            "Improved",
            "Worsened",
        ],
        default="Unchanged",
    )

    outcome_df = pd.DataFrame(
        {
            "query_id": paired_df["query_id"],
            "condition_a": condition_a,
            "condition_b": condition_b,
            "mrr_a": values_a,
            "mrr_b": values_b,
            "difference_b_minus_a": differences,
            "outcome_for_condition_b": outcome_labels,
        }
    )

    return result, outcome_df


# ============================================================
# TEXT REPORT
# ============================================================

def create_summary_report(
    results: list[dict[str, Any]],
    paired_query_count: int,
    selected_files: dict[str, Path],
) -> str:
    lines = [
        "PAIRED WILCOXON MRR ANALYSIS",
        "=" * 32,
        "",
        f"Shared queries analysed: {paired_query_count}",
        f"Significance threshold: alpha = {ALPHA}",
        (
            f"Bootstrap confidence interval: "
            f"{int(BOOTSTRAP_CONFIDENCE * 100)}%"
        ),
        (
            f"Bootstrap iterations: "
            f"{BOOTSTRAP_ITERATIONS}"
        ),
        "",
        "Metric files used:",
    ]

    for condition, path in selected_files.items():
        lines.append(
            f"- {condition}: {path}"
        )

    lines.extend(
        [
            "",
            "STATISTICAL RESULTS",
            "-" * 19,
            "",
        ]
    )

    for result in results:
        significance = (
            "Statistically significant"
            if result["significant_at_0_05"]
            else "Not statistically significant"
        )

        lines.extend(
            [
                (
                    f"{result['condition_a']} vs "
                    f"{result['condition_b']}"
                ),
                (
                    f"Mean MRR: "
                    f"{result['mean_mrr_a']:.4f} -> "
                    f"{result['mean_mrr_b']:.4f}"
                ),
                (
                    f"Median MRR: "
                    f"{result['median_mrr_a']:.4f} -> "
                    f"{result['median_mrr_b']:.4f}"
                ),
                (
                    f"Mean difference (B - A): "
                    f"{result['mean_difference_b_minus_a']:.4f}"
                ),
                (
                    "95% bootstrap CI for mean difference: "
                    f"[{result['bootstrap_ci_95_lower']:.4f}, "
                    f"{result['bootstrap_ci_95_upper']:.4f}]"
                ),
                (
                    "Improved / unchanged / worsened: "
                    f"{result['queries_improved_in_b']} / "
                    f"{result['queries_unchanged']} / "
                    f"{result['queries_worsened_in_b']}"
                ),
                (
                    f"Wilcoxon statistic: "
                    f"{result['wilcoxon_statistic']:.4f}"
                ),
                (
                    f"p-value: "
                    f"{result['p_value']:.8g}"
                ),
                (
                    f"Conclusion: {significance}"
                ),
                (
                    f"Rank-biserial effect size: "
                    f"{result['rank_biserial_effect_size']:.4f} "
                    f"({result['effect_magnitude']})"
                ),
                (
                    f"Direction: {result['direction']}"
                ),
                "",
            ]
        )

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    paired_df, selected_files = (
        build_paired_dataset()
    )

    paired_df.to_csv(
        PAIRED_VALUES_FILE,
        index=False,
    )

    comparison_results: list[
        dict[str, Any]
    ] = []

    query_outcome_frames: list[
        pd.DataFrame
    ] = []

    for condition_a, condition_b in COMPARISONS:
        result, outcome_df = run_comparison(
            paired_df,
            condition_a,
            condition_b,
        )

        comparison_results.append(
            result
        )

        query_outcome_frames.append(
            outcome_df
        )

    results_df = pd.DataFrame(
        comparison_results
    )

    outcomes_df = pd.concat(
        query_outcome_frames,
        ignore_index=True,
    )

    results_df.to_csv(
        WILCOXON_RESULTS_FILE,
        index=False,
    )

    outcomes_df.to_csv(
        QUERY_OUTCOMES_FILE,
        index=False,
    )

    report = create_summary_report(
        results=comparison_results,
        paired_query_count=len(paired_df),
        selected_files=selected_files,
    )

    SUMMARY_FILE.write_text(
        report,
        encoding="utf-8",
    )

    print()
    print(report)

    print("FILES CREATED")
    print("-------------")
    print(
        f"Paired MRR values:\n"
        f"{PAIRED_VALUES_FILE}"
    )
    print()
    print(
        f"Wilcoxon test results:\n"
        f"{WILCOXON_RESULTS_FILE}"
    )
    print()
    print(
        f"Per-query outcomes:\n"
        f"{QUERY_OUTCOMES_FILE}"
    )
    print()
    print(
        f"Text summary:\n"
        f"{SUMMARY_FILE}"
    )


if __name__ == "__main__":
    main()