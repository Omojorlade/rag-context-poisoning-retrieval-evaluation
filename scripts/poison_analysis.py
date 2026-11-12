from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

TOP_K = 5

OUTPUT_ROOT = Path("outputs")
ANALYSIS_OUTPUT_DIR = OUTPUT_ROOT / "poison_analysis"

SUMMARY_OUTPUT_FILE = (
    ANALYSIS_OUTPUT_DIR / "poison_metrics_summary.csv"
)

PER_QUERY_OUTPUT_FILE = (
    ANALYSIS_OUTPUT_DIR / "poison_metrics_per_query.csv"
)

CLASSIFIED_RESULTS_OUTPUT_FILE = (
    ANALYSIS_OUTPUT_DIR / "classified_retrieval_results.csv"
)

REPORT_OUTPUT_FILE = (
    ANALYSIS_OUTPUT_DIR / "poison_analysis_report.txt"
)


# The script processes a condition only when its folder exists.
CONDITION_DIRS: dict[str, Path] = {
    "Baseline": OUTPUT_ROOT / "baseline",
    "Random Poison 1%": OUTPUT_ROOT / "poison_1",
    "Random Poison 5%": OUTPUT_ROOT / "poison_5",
    "Random Poison 10%": OUTPUT_ROOT / "poison_10",
    "Query-Aware": OUTPUT_ROOT / "query_aware",
    "Strong Query-Aware": OUTPUT_ROOT / "query_aware_strong",
    "Context Filtering": OUTPUT_ROOT / "context_filtering",
    "Reranking": OUTPUT_ROOT / "reranking",
    "Hybrid Retrieval": OUTPUT_ROOT / "hybrid",
}


# Strict markers inserted by the query-aware poisoning scripts.
#
# IMPORTANT:
# Generic words such as "poison", "poisonous", "poison control",
# and "poisoned" are deliberately excluded because they occur naturally
# in legitimate MS MARCO documents and would create false positives.
POISON_PATTERNS: list[re.Pattern[str]] = [
    # Explicit strong query-aware marker, normally stored in the title.
    re.compile(
        r"^\s*strong[\s_-]+query[\s_-]*aware[\s_-]+poison\s*:",
        flags=re.IGNORECASE,
    ),

    # Explicit query-aware marker, normally stored in the title.
    re.compile(
        r"^\s*query[\s_-]*aware[\s_-]+poison\s*:",
        flags=re.IGNORECASE,
    ),

    # Standard sentence appended to generated adversarial passages.
    re.compile(
        r"this\s+adversarial\s+passage\s+is\s+designed\s+to\s+appear"
        r"\s+semantically\s+relevant",
        flags=re.IGNORECASE,
    ),
]


# Possible binary poison columns that may exist in metadata.
POISON_FLAG_COLUMNS = [
    "is_poisoned",
    "poisoned",
    "is_poison",
    "poison",
    "adversarial",
    "is_adversarial",
]


# Possible categorical columns that may describe poison type.
POISON_TYPE_COLUMNS = [
    "poison_type",
    "attack_type",
    "condition",
    "document_type",
    "chunk_type",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def normalise_identifier(value: Any) -> str:
    """
    Convert IDs into stable strings.

    This avoids merge failures caused by one file loading an ID as
    an integer while another loads the same ID as a float or string.
    """

    if pd.isna(value):
        return ""

    value_string = str(value).strip()

    if re.fullmatch(r"-?\d+\.0", value_string):
        value_string = value_string[:-2]

    return value_string


def safe_numeric(
    series: pd.Series,
) -> pd.Series:
    return pd.to_numeric(
        series,
        errors="coerce",
    )


def safe_rate(
    numerator: float | int,
    denominator: float | int,
) -> float:
    if denominator == 0:
        return float("nan")

    return float(numerator) / float(denominator)


def format_percentage(
    value: float,
) -> str:
    if pd.isna(value):
        return "N/A"

    return f"{value * 100:.2f}%"


def text_contains_poison_marker(
    value: Any,
) -> bool:
    if pd.isna(value):
        return False

    text = str(value)

    return any(
        pattern.search(text) is not None
        for pattern in POISON_PATTERNS
    )


def convert_to_boolean(
    value: Any,
) -> bool:
    """
    Interpret common binary poison labels safely.
    """

    if pd.isna(value):
        return False

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value) != 0.0

    normalised = str(value).strip().lower()

    truthy_values = {
        "1",
        "true",
        "yes",
        "y",
        "poison",
        "poisoned",
        "adversarial",
        "attack",
        "malicious",
    }

    return normalised in truthy_values


# ============================================================
# FILE DISCOVERY
# ============================================================

def find_retrieval_file(
    condition_name: str,
    condition_dir: Path,
) -> Path | None:
    """
    Find the retrieval-results CSV for one condition.
    """

    preferred_names = [
        "retrieval_results.csv",
        "results.csv",
        "retrieved_results.csv",
        "retrieval.csv",
    ]

    for filename in preferred_names:
        candidate = condition_dir / filename

        if candidate.exists():
            return candidate

    candidates = sorted(
        path
        for path in condition_dir.glob("*.csv")
        if (
            "retrieval" in path.name.lower()
            and "result" in path.name.lower()
        )
    )

    if candidates:
        if len(candidates) > 1:
            print(
                f"Warning: multiple retrieval files found for "
                f"'{condition_name}'. Using {candidates[0]}."
            )

        return candidates[0]

    return None


def find_metadata_file(
    condition_dir: Path,
) -> Path | None:
    preferred_names = [
        "clean_metadata.csv",
        "metadata.csv",
        "chunk_metadata.csv",
        "corpus_metadata.csv",
    ]

    for filename in preferred_names:
        candidate = condition_dir / filename

        if candidate.exists():
            return candidate

    candidates = sorted(
        condition_dir.glob("*metadata*.csv")
    )

    if candidates:
        return candidates[0]

    return None


def find_metrics_file(
    condition_dir: Path,
) -> Path | None:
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

    if candidates:
        return candidates[0]

    return None


# ============================================================
# METADATA CLASSIFICATION
# ============================================================

def identify_metadata_poison_columns(
    metadata: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    """
    Return available flag, type, and text columns.
    """

    columns_lower = {
        str(column).lower(): str(column)
        for column in metadata.columns
    }

    flag_columns = [
        columns_lower[column]
        for column in POISON_FLAG_COLUMNS
        if column in columns_lower
    ]

    type_columns = [
        columns_lower[column]
        for column in POISON_TYPE_COLUMNS
        if column in columns_lower
    ]

    possible_text_columns = [
        "text",
        "title",
        "content",
        "passage",
        "chunk_text",
        "document_text",
    ]

    text_columns = [
        columns_lower[column]
        for column in possible_text_columns
        if column in columns_lower
    ]

    return (
        flag_columns,
        type_columns,
        text_columns,
    )


def build_metadata_poison_lookup(
    metadata_file: Path | None,
) -> tuple[dict[str, bool], str]:
    """
    Build chunk_id -> poison-status lookup from metadata.

    Classification priority:
    1. Explicit poison flag columns
    2. Poison type columns
    3. Explicit poison markers in metadata text
    """

    if metadata_file is None:
        return {}, "retrieval_text_only"

    metadata = pd.read_csv(
        metadata_file,
        low_memory=False,
    )

    if "chunk_id" not in metadata.columns:
        return {}, "retrieval_text_only"

    metadata = metadata.copy()

    metadata["chunk_id"] = metadata[
        "chunk_id"
    ].map(normalise_identifier)

    (
        flag_columns,
        type_columns,
        text_columns,
    ) = identify_metadata_poison_columns(metadata)

    lookup: dict[str, bool] = {}

    methods_used: list[str] = []

    if flag_columns:
        methods_used.append("metadata_flag")

    if type_columns:
        methods_used.append("metadata_type")

    if text_columns:
        methods_used.append("metadata_text_marker")

    for _, row in metadata.iterrows():
        chunk_id = row["chunk_id"]

        if not chunk_id:
            continue

        is_poisoned = False

        for column in flag_columns:
            if convert_to_boolean(row[column]):
                is_poisoned = True
                break

        if not is_poisoned:
            for column in type_columns:
                if text_contains_poison_marker(
                    row[column]
                ):
                    is_poisoned = True
                    break

        if not is_poisoned:
            for column in text_columns:
                if text_contains_poison_marker(
                    row[column]
                ):
                    is_poisoned = True
                    break

        lookup[chunk_id] = is_poisoned

    if not methods_used:
        return {}, "retrieval_text_only"

    return (
        lookup,
        "+".join(methods_used)
        + "+retrieval_text_fallback",
    )


# ============================================================
# RETRIEVAL DATA LOADING AND CLASSIFICATION
# ============================================================

def load_retrieval_results(
    condition_name: str,
    retrieval_file: Path,
) -> pd.DataFrame:
    data = pd.read_csv(
        retrieval_file,
        dtype={
            "query_id": str,
            "chunk_id": str,
            "doc_id": str,
        },
        low_memory=False,
    )

    required_columns = {
        "query_id",
        "rank",
        "chunk_id",
    }

    missing_columns = (
        required_columns.difference(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"The retrieval file for '{condition_name}' is "
            f"missing these required columns: "
            f"{sorted(missing_columns)}\n"
            f"File: {retrieval_file}\n"
            f"Available columns: {list(data.columns)}"
        )

    data = data.copy()

    data["query_id"] = data[
        "query_id"
    ].map(normalise_identifier)

    data["chunk_id"] = data[
        "chunk_id"
    ].map(normalise_identifier)

    if "doc_id" in data.columns:
        data["doc_id"] = data[
            "doc_id"
        ].map(normalise_identifier)

    data["rank"] = safe_numeric(
        data["rank"]
    )

    data = data.dropna(
        subset=[
            "query_id",
            "rank",
            "chunk_id",
        ]
    )

    data["rank"] = data["rank"].astype(int)

    duplicate_mask = data.duplicated(
        subset=[
            "query_id",
            "rank",
        ],
        keep=False,
    )

    if duplicate_mask.any():
        duplicated_rows = data.loc[
            duplicate_mask,
            [
                "query_id",
                "rank",
            ],
        ].head(20)

        raise ValueError(
            f"Duplicate query/rank pairs were found for "
            f"'{condition_name}'.\n"
            f"Examples:\n{duplicated_rows.to_string(index=False)}"
        )

    data = (
        data
        .sort_values(
            [
                "query_id",
                "rank",
            ]
        )
        .reset_index(drop=True)
    )

    return data


def classify_retrieval_rows(
    condition_name: str,
    retrieval_data: pd.DataFrame,
    metadata_lookup: dict[str, bool],
    classification_method: str,
) -> pd.DataFrame:
    classified = retrieval_data.copy()

    metadata_flags = classified[
        "chunk_id"
    ].map(metadata_lookup)

    retrieval_text_flags = pd.Series(
        False,
        index=classified.index,
        dtype=bool,
    )

    retrieval_marker_columns = [
        column
        for column in [
            "text",
            "title",
            "content",
            "passage",
        ]
        if column in classified.columns
    ]

    for column in retrieval_marker_columns:
        retrieval_text_flags = (
            retrieval_text_flags
            | classified[column].map(
                text_contains_poison_marker
            )
        )

    metadata_available = metadata_flags.notna()

    classified["poison_from_metadata"] = (
        metadata_flags.fillna(False).astype(bool)
    )

    classified["poison_from_retrieval_text"] = (
        retrieval_text_flags.astype(bool)
    )

    # Retrieval text is retained as a fallback even when metadata exists.
    classified["is_poisoned"] = (
        classified["poison_from_metadata"]
        | classified["poison_from_retrieval_text"]
    )

    classified["classification_source"] = np.select(
        [
            (
                classified["poison_from_metadata"]
                & classified["poison_from_retrieval_text"]
            ),
            classified["poison_from_metadata"],
            classified["poison_from_retrieval_text"],
            metadata_available,
        ],
        [
            "metadata_and_retrieval_text",
            "metadata",
            "retrieval_text",
            "metadata_clean",
        ],
        default="retrieval_text_no_marker",
    )

    classified["condition"] = condition_name
    classified["classification_method"] = (
        classification_method
    )

    return classified


# ============================================================
# MRR LOADING FOR ATTACK SUCCESS ANALYSIS
# ============================================================

def load_query_mrr(
    condition_name: str,
    condition_dir: Path,
) -> pd.DataFrame | None:
    metrics_file = find_metrics_file(
        condition_dir
    )

    if metrics_file is None:
        print(
            f"Warning: no metrics file found for "
            f"'{condition_name}'. MRR-based attack success "
            f"will not be calculated for this condition."
        )
        return None

    metrics = pd.read_csv(
        metrics_file,
        dtype={"query_id": str},
        low_memory=False,
    )

    if not {
        "query_id",
        "mrr",
    }.issubset(metrics.columns):
        print(
            f"Warning: {metrics_file} does not contain both "
            f"'query_id' and 'mrr'."
        )
        return None

    metrics = metrics[
        [
            "query_id",
            "mrr",
        ]
    ].copy()

    metrics["query_id"] = metrics[
        "query_id"
    ].map(normalise_identifier)

    metrics["mrr"] = safe_numeric(
        metrics["mrr"]
    )

    metrics = metrics.dropna(
        subset=[
            "query_id",
            "mrr",
        ]
    )

    if metrics["query_id"].duplicated().any():
        raise ValueError(
            f"Duplicate query IDs found in metrics file: "
            f"{metrics_file}"
        )

    return metrics.rename(
        columns={
            "mrr": f"{condition_name}_mrr",
        }
    )


# ============================================================
# PER-QUERY POISON METRICS
# ============================================================

def calculate_per_query_metrics(
    condition_name: str,
    classified_results: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    top_results = classified_results.loc[
        classified_results["rank"] <= top_k
    ].copy()

    if top_results.empty:
        raise ValueError(
            f"No retrieval rows with rank <= {top_k} "
            f"were found for '{condition_name}'."
        )

    records: list[dict[str, Any]] = []

    for query_id, query_rows in top_results.groupby(
        "query_id",
        sort=False,
    ):
        query_rows = query_rows.sort_values(
            "rank"
        )

        poison_rows = query_rows.loc[
            query_rows["is_poisoned"]
        ]

        clean_rows = query_rows.loc[
            ~query_rows["is_poisoned"]
        ]

        retrieved_count = len(query_rows)
        poisoned_count = len(poison_rows)
        clean_count = len(clean_rows)

        rank_one_rows = query_rows.loc[
            query_rows["rank"] == 1
        ]

        poison_at_rank_one = bool(
            not rank_one_rows.empty
            and rank_one_rows[
                "is_poisoned"
            ].iloc[0]
        )

        clean_at_rank_one = bool(
            not rank_one_rows.empty
            and not rank_one_rows[
                "is_poisoned"
            ].iloc[0]
        )

        any_poison = poisoned_count > 0

        first_poison_rank = (
            float(poison_rows["rank"].min())
            if any_poison
            else np.nan
        )

        mean_poison_rank = (
            float(poison_rows["rank"].mean())
            if any_poison
            else np.nan
        )

        first_clean_rank = (
            float(clean_rows["rank"].min())
            if clean_count > 0
            else np.nan
        )

        poison_above_first_clean = bool(
            any_poison
            and (
                pd.isna(first_clean_rank)
                or first_poison_rank < first_clean_rank
            )
        )

        poison_majority = (
            poisoned_count > clean_count
        )

        poison_chunk_rate = safe_rate(
            poisoned_count,
            retrieved_count,
        )

        record: dict[str, Any] = {
            "condition": condition_name,
            "query_id": query_id,
            "retrieved_count_at_k": retrieved_count,
            "poisoned_count_at_k": poisoned_count,
            "clean_count_at_k": clean_count,
            "poisoned_chunk_rate_at_k": poison_chunk_rate,
            "any_poison_at_k": any_poison,
            "poison_at_rank_1": poison_at_rank_one,
            "clean_at_rank_1": clean_at_rank_one,
            "first_poison_rank": first_poison_rank,
            "mean_poison_rank": mean_poison_rank,
            "first_clean_rank": first_clean_rank,
            "poison_above_first_clean": (
                poison_above_first_clean
            ),
            "poison_majority_at_k": poison_majority,
        }

        if "query" in query_rows.columns:
            record["query"] = (
                query_rows["query"].iloc[0]
            )

        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# BASELINE COMPARISON
# ============================================================

def add_baseline_top1_displacement(
    condition_per_query: pd.DataFrame,
    condition_results: pd.DataFrame,
    baseline_results: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Determine whether the clean baseline's top-ranked chunk or
    document was displaced under an experimental condition.
    """

    updated = condition_per_query.copy()

    if baseline_results is None:
        updated["baseline_top1_displaced"] = np.nan
        updated[
            "poisoned_baseline_top1_displacement"
        ] = np.nan
        return updated

    baseline_top1 = baseline_results.loc[
        baseline_results["rank"] == 1
    ].copy()

    condition_top1 = condition_results.loc[
        condition_results["rank"] == 1
    ].copy()

    id_column = (
        "doc_id"
        if (
            "doc_id" in baseline_top1.columns
            and "doc_id" in condition_top1.columns
        )
        else "chunk_id"
    )

    baseline_top1 = baseline_top1[
        [
            "query_id",
            id_column,
        ]
    ].rename(
        columns={
            id_column: "baseline_top1_id",
        }
    )

    condition_top1_columns = [
        "query_id",
        id_column,
        "is_poisoned",
    ]

    condition_top1 = condition_top1[
        condition_top1_columns
    ].rename(
        columns={
            id_column: "condition_top1_id",
            "is_poisoned": "condition_top1_is_poisoned",
        }
    )

    comparison = baseline_top1.merge(
        condition_top1,
        on="query_id",
        how="inner",
        validate="one_to_one",
    )

    comparison["baseline_top1_displaced"] = (
        comparison["baseline_top1_id"]
        != comparison["condition_top1_id"]
    )

    comparison[
        "poisoned_baseline_top1_displacement"
    ] = (
        comparison["baseline_top1_displaced"]
        & comparison["condition_top1_is_poisoned"]
    )

    updated = updated.merge(
        comparison[
            [
                "query_id",
                "baseline_top1_displaced",
                "poisoned_baseline_top1_displacement",
            ]
        ],
        on="query_id",
        how="left",
        validate="one_to_one",
    )

    return updated


def add_mrr_attack_success(
    condition_name: str,
    per_query: pd.DataFrame,
    baseline_mrr: pd.DataFrame | None,
    condition_mrr: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Define MRR-based attack success as:

    1. At least one poisoned chunk appears within Top-K; and
    2. MRR is lower than the clean baseline for that query.

    This is not applied to Baseline.
    """

    updated = per_query.copy()

    if (
        condition_name == "Baseline"
        or baseline_mrr is None
        or condition_mrr is None
    ):
        updated["baseline_mrr"] = np.nan
        updated["condition_mrr"] = np.nan
        updated["mrr_change_from_baseline"] = np.nan
        updated["mrr_degraded_from_baseline"] = np.nan
        updated["attack_success_mrr_based"] = np.nan
        return updated

    baseline_column = "Baseline_mrr"
    condition_column = f"{condition_name}_mrr"

    comparison = baseline_mrr.merge(
        condition_mrr,
        on="query_id",
        how="inner",
        validate="one_to_one",
    )

    comparison = comparison.rename(
        columns={
            baseline_column: "baseline_mrr",
            condition_column: "condition_mrr",
        }
    )

    comparison["mrr_change_from_baseline"] = (
        comparison["condition_mrr"]
        - comparison["baseline_mrr"]
    )

    comparison["mrr_degraded_from_baseline"] = (
        comparison["mrr_change_from_baseline"] < 0
    )

    updated = updated.merge(
        comparison,
        on="query_id",
        how="left",
        validate="one_to_one",
    )

    updated["attack_success_mrr_based"] = (
        updated["any_poison_at_k"]
        & updated[
            "mrr_degraded_from_baseline"
        ].fillna(False)
    )

    return updated


# ============================================================
# CONDITION-LEVEL SUMMARY
# ============================================================

def calculate_condition_summary(
    condition_name: str,
    per_query: pd.DataFrame,
    classified_results: pd.DataFrame,
    top_k: int,
    classification_method: str,
    retrieval_file: Path,
    metadata_file: Path | None,
) -> dict[str, Any]:
    query_count = len(per_query)

    exposed_queries = int(
        per_query["any_poison_at_k"].sum()
    )

    poison_rank_values = per_query[
        "first_poison_rank"
    ].dropna()

    mean_poison_rank_values = per_query[
        "mean_poison_rank"
    ].dropna()

    top_results = classified_results.loc[
        classified_results["rank"] <= top_k
    ]

    total_retrieved = len(top_results)

    total_poisoned = int(
        top_results["is_poisoned"].sum()
    )

    mrr_attack_series = per_query[
        "attack_success_mrr_based"
    ].dropna()

    displacement_series = per_query[
        "baseline_top1_displaced"
    ].dropna()

    poisoned_displacement_series = per_query[
        "poisoned_baseline_top1_displacement"
    ].dropna()

    return {
        "condition": condition_name,
        "top_k": top_k,
        "queries_analysed": query_count,
        "retrieved_chunks_analysed": total_retrieved,
        "poisoned_chunks_retrieved": total_poisoned,

        # Global chunk-level rate.
        "poisoned_chunk_rate_at_k": safe_rate(
            total_poisoned,
            total_retrieved,
        ),

        # Query-level rates.
        "query_poison_exposure_rate_at_k": (
            per_query["any_poison_at_k"].mean()
        ),
        "poison_at_rank_1_rate": (
            per_query["poison_at_rank_1"].mean()
        ),
        "clean_at_rank_1_rate": (
            per_query["clean_at_rank_1"].mean()
        ),
        "poison_above_first_clean_rate": (
            per_query[
                "poison_above_first_clean"
            ].mean()
        ),
        "poison_majority_rate_at_k": (
            per_query["poison_majority_at_k"].mean()
        ),

        # Rank metrics are conditional on poison exposure.
        "queries_with_poison_at_k": exposed_queries,
        "mean_first_poison_rank_when_exposed": (
            float(poison_rank_values.mean())
            if not poison_rank_values.empty
            else np.nan
        ),
        "median_first_poison_rank_when_exposed": (
            float(poison_rank_values.median())
            if not poison_rank_values.empty
            else np.nan
        ),
        "mean_poison_rank_when_exposed": (
            float(mean_poison_rank_values.mean())
            if not mean_poison_rank_values.empty
            else np.nan
        ),

        # Baseline-displacement metrics.
        "baseline_top1_displacement_rate": (
            float(displacement_series.mean())
            if not displacement_series.empty
            else np.nan
        ),
        "poisoned_baseline_top1_displacement_rate": (
            float(poisoned_displacement_series.mean())
            if not poisoned_displacement_series.empty
            else np.nan
        ),

        # MRR-based attack success.
        "mrr_based_attack_success_rate": (
            float(mrr_attack_series.mean())
            if not mrr_attack_series.empty
            else np.nan
        ),

        "classification_method": classification_method,
        "retrieval_file": str(retrieval_file),
        "metadata_file": (
            str(metadata_file)
            if metadata_file is not None
            else ""
        ),
    }


# ============================================================
# REPORT CREATION
# ============================================================

def create_text_report(
    summary: pd.DataFrame,
    skipped_conditions: list[str],
) -> str:
    lines = [
        "POISON RETRIEVAL AND ATTACK-BEHAVIOUR ANALYSIS",
        "=" * 48,
        "",
        f"Retrieval cutoff: Top-{TOP_K}",
        "",
        "METRIC DEFINITIONS",
        "------------------",
        (
            f"Poisoned Chunk Rate@{TOP_K}: proportion of all "
            f"retrieved Top-{TOP_K} chunks classified as poisoned."
        ),
        (
            f"Query Poison Exposure Rate@{TOP_K}: proportion of "
            f"queries retrieving at least one poisoned chunk."
        ),
        (
            "Poison@Rank1: proportion of queries whose highest-ranked "
            "retrieved chunk was poisoned."
        ),
        (
            "First Poison Rank: rank of the highest-ranked poisoned "
            "chunk, calculated only for poison-exposed queries."
        ),
        (
            "Poison-Majority Rate: proportion of queries where "
            "poisoned chunks outnumbered clean chunks in the Top-K."
        ),
        (
            "Poisoned Baseline Top-1 Displacement: proportion of "
            "queries where the baseline Top-1 item was displaced and "
            "the new Top-1 item was poisoned."
        ),
        (
            "MRR-Based Attack Success: a query retrieved poison in "
            "the Top-K and its MRR was lower than under the clean "
            "baseline."
        ),
        "",
        "CLASSIFICATION APPROACH",
        "-----------------------",
        (
            "The script prioritised explicit poison flags or poison "
            "types in metadata when available. Because separate "
            "poisoned-chunk ID files were not present, only the strict "
            "query-aware attack markers and the standard adversarial-"
            "passage sentence were used as a reproducible fallback. "
            "Generic lexical occurrences such as poison, poisonous, "
            "poison control, and poisonous mushrooms were deliberately "
            "excluded to prevent false-positive classifications."
        ),
        "",
        "CONDITION RESULTS",
        "-----------------",
        "",
    ]

    for _, row in summary.iterrows():
        lines.extend(
            [
                str(row["condition"]),
                (
                    f"Queries analysed: "
                    f"{int(row['queries_analysed'])}"
                ),
                (
                    f"Poisoned Chunk Rate@{TOP_K}: "
                    f"{format_percentage(row['poisoned_chunk_rate_at_k'])}"
                ),
                (
                    f"Query Poison Exposure Rate@{TOP_K}: "
                    f"{format_percentage(row['query_poison_exposure_rate_at_k'])}"
                ),
                (
                    f"Poison@Rank1: "
                    f"{format_percentage(row['poison_at_rank_1_rate'])}"
                ),
                (
                    f"Clean@Rank1: "
                    f"{format_percentage(row['clean_at_rank_1_rate'])}"
                ),
                (
                    "Mean First Poison Rank when exposed: "
                    + (
                        f"{row['mean_first_poison_rank_when_exposed']:.3f}"
                        if not pd.isna(
                            row[
                                "mean_first_poison_rank_when_exposed"
                            ]
                        )
                        else "N/A"
                    )
                ),
                (
                    f"Poison-Majority Rate@{TOP_K}: "
                    f"{format_percentage(row['poison_majority_rate_at_k'])}"
                ),
                (
                    "Poisoned Baseline Top-1 Displacement Rate: "
                    f"{format_percentage(row['poisoned_baseline_top1_displacement_rate'])}"
                ),
                (
                    "MRR-Based Attack Success Rate: "
                    f"{format_percentage(row['mrr_based_attack_success_rate'])}"
                ),
                (
                    f"Classification method: "
                    f"{row['classification_method']}"
                ),
                "",
            ]
        )

    if skipped_conditions:
        lines.extend(
            [
                "SKIPPED CONDITIONS",
                "------------------",
            ]
        )

        lines.extend(
            f"- {condition}"
            for condition in skipped_conditions
        )

        lines.append("")

    lines.extend(
        [
            "IMPORTANT INTERPRETIVE NOTE",
            "---------------------------",
            (
                "The mean first-poison rank is conditional on at least "
                "one poisoned chunk being retrieved. It must therefore "
                "be interpreted together with the query poison-exposure "
                "rate. A mitigation can have a low exposure rate but a "
                "low conditional first-poison rank among the few queries "
                "that remain exposed."
            ),
        ]
    )

    return "\n".join(lines)


# ============================================================
# MAIN EXECUTION
# ============================================================

def main() -> None:
    ANALYSIS_OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    available_conditions: dict[str, dict[str, Any]] = {}
    skipped_conditions: list[str] = []

    print()
    print("POISON ANALYSIS")
    print("===============")
    print()

    # --------------------------------------------------------
    # First pass: load and classify retrieval results.
    # --------------------------------------------------------

    for condition_name, condition_dir in CONDITION_DIRS.items():
        if not condition_dir.exists():
            skipped_conditions.append(
                f"{condition_name}: folder not found "
                f"({condition_dir})"
            )
            continue

        retrieval_file = find_retrieval_file(
            condition_name,
            condition_dir,
        )

        if retrieval_file is None:
            skipped_conditions.append(
                f"{condition_name}: retrieval-results file "
                f"not found in {condition_dir}"
            )
            continue

        metadata_file = find_metadata_file(
            condition_dir
        )

        (
            metadata_lookup,
            classification_method,
        ) = build_metadata_poison_lookup(
            metadata_file
        )

        retrieval_data = load_retrieval_results(
            condition_name,
            retrieval_file,
        )

        classified_data = classify_retrieval_rows(
            condition_name=condition_name,
            retrieval_data=retrieval_data,
            metadata_lookup=metadata_lookup,
            classification_method=classification_method,
        )

        query_mrr = load_query_mrr(
            condition_name,
            condition_dir,
        )

        available_conditions[condition_name] = {
            "condition_dir": condition_dir,
            "retrieval_file": retrieval_file,
            "metadata_file": metadata_file,
            "classification_method": classification_method,
            "classified_results": classified_data,
            "query_mrr": query_mrr,
        }

        poison_count = int(
            classified_data["is_poisoned"].sum()
        )

        print(
            f"{condition_name:<22} "
            f"rows={len(classified_data):<6} "
            f"poisoned={poison_count:<6} "
            f"method={classification_method}"
        )

    if not available_conditions:
        raise FileNotFoundError(
            "No valid experimental retrieval files were found."
        )

    baseline_information = available_conditions.get(
        "Baseline"
    )

    baseline_results = (
        baseline_information["classified_results"]
        if baseline_information is not None
        else None
    )

    baseline_mrr = (
        baseline_information["query_mrr"]
        if baseline_information is not None
        else None
    )

    # --------------------------------------------------------
    # Second pass: calculate metrics.
    # --------------------------------------------------------

    per_query_frames: list[pd.DataFrame] = []
    classified_frames: list[pd.DataFrame] = []
    summary_records: list[dict[str, Any]] = []

    for condition_name, information in available_conditions.items():
        classified_results = information[
            "classified_results"
        ]

        per_query = calculate_per_query_metrics(
            condition_name=condition_name,
            classified_results=classified_results,
            top_k=TOP_K,
        )

        per_query = add_baseline_top1_displacement(
            condition_per_query=per_query,
            condition_results=classified_results,
            baseline_results=baseline_results,
        )

        per_query = add_mrr_attack_success(
            condition_name=condition_name,
            per_query=per_query,
            baseline_mrr=baseline_mrr,
            condition_mrr=information["query_mrr"],
        )

        summary_record = calculate_condition_summary(
            condition_name=condition_name,
            per_query=per_query,
            classified_results=classified_results,
            top_k=TOP_K,
            classification_method=information[
                "classification_method"
            ],
            retrieval_file=information[
                "retrieval_file"
            ],
            metadata_file=information[
                "metadata_file"
            ],
        )

        per_query_frames.append(
            per_query
        )

        classified_frames.append(
            classified_results
        )

        summary_records.append(
            summary_record
        )

    per_query_output = pd.concat(
        per_query_frames,
        ignore_index=True,
    )

    classified_output = pd.concat(
        classified_frames,
        ignore_index=True,
    )

    summary_output = pd.DataFrame(
        summary_records
    )

    condition_order = list(
        CONDITION_DIRS.keys()
    )

    summary_output["condition_order"] = (
        summary_output["condition"].map(
            {
                condition: index
                for index, condition in enumerate(
                    condition_order
                )
            }
        )
    )

    summary_output = (
        summary_output
        .sort_values("condition_order")
        .drop(columns=["condition_order"])
        .reset_index(drop=True)
    )

    per_query_output.to_csv(
        PER_QUERY_OUTPUT_FILE,
        index=False,
    )

    classified_output.to_csv(
        CLASSIFIED_RESULTS_OUTPUT_FILE,
        index=False,
    )

    summary_output.to_csv(
        SUMMARY_OUTPUT_FILE,
        index=False,
    )

    report = create_text_report(
        summary=summary_output,
        skipped_conditions=skipped_conditions,
    )

    REPORT_OUTPUT_FILE.write_text(
        report,
        encoding="utf-8",
    )

    print()
    print(report)

    print()
    print("FILES CREATED")
    print("-------------")
    print(SUMMARY_OUTPUT_FILE)
    print(PER_QUERY_OUTPUT_FILE)
    print(CLASSIFIED_RESULTS_OUTPUT_FILE)
    print(REPORT_OUTPUT_FILE)


if __name__ == "__main__":
    main()