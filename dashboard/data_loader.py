from pathlib import Path
import re

import pandas as pd
import streamlit as st


# =========================================================
# Project paths
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"

POISON_ANALYSIS_DIR = OUTPUTS_DIR / "poison_analysis"

POISON_SUMMARY_FILE = (
    POISON_ANALYSIS_DIR / "poison_metrics_summary.csv"
)

POISON_PER_QUERY_FILE = (
    POISON_ANALYSIS_DIR / "poison_metrics_per_query.csv"
)


# =========================================================
# Retrieval result files
# =========================================================

RESULT_FILES = {
    "Baseline": OUTPUTS_DIR / "baseline" / "baseline_results.csv",
    "Random Poisoning": OUTPUTS_DIR / "poison_10" / "retrieval_results.csv",
    "Weak Query-Aware": OUTPUTS_DIR / "query_aware" / "retrieval_results.csv",
    "Strong Query-Aware": (
        OUTPUTS_DIR / "query_aware_strong" / "retrieval_results.csv"
    ),
    "Context Filtering": (
        OUTPUTS_DIR / "context_filtering" / "retrieval_results.csv"
    ),
    "Reranking": OUTPUTS_DIR / "reranking" / "retrieval_results.csv",
    "Hybrid Retrieval": OUTPUTS_DIR / "hybrid" / "retrieval_results.csv",
}


# =========================================================
# Existing retrieval metrics
#
# These values remain as a fallback so that the current
# dashboard continues to work when an automatically generated
# evaluation summary file is unavailable.
# =========================================================

FALLBACK_METRICS = pd.DataFrame(
    [
        {
            "condition": "Baseline",
            "precision_at_5": 0.1130,
            "recall_at_5": 0.5650,
            "mrr": 0.5483,
            "hit_rate": 0.5650,
            "set_odr": 0.0000,
            "rank_aware_odr": 0.0000,
        },
        {
            "condition": "Random Poisoning",
            "precision_at_5": 0.1130,
            "recall_at_5": 0.5650,
            "mrr": 0.5483,
            "hit_rate": 0.5650,
            "set_odr": 0.3080,
            "rank_aware_odr": 0.0000,
        },
        {
            "condition": "Weak Query-Aware",
            "precision_at_5": 0.1130,
            "recall_at_5": 0.5650,
            "mrr": 0.5317,
            "hit_rate": 0.5650,
            "set_odr": 0.3410,
            "rank_aware_odr": 0.0895,
        },
        {
            "condition": "Strong Query-Aware",
            "precision_at_5": 0.1120,
            "recall_at_5": 0.5600,
            "mrr": 0.3550,
            "hit_rate": 0.5600,
            "set_odr": 0.4290,
            "rank_aware_odr": 0.2948,
        },
        {
            "condition": "Context Filtering",
            "precision_at_5": 0.1120,
            "recall_at_5": 0.5600,
            "mrr": 0.5458,
            "hit_rate": 0.5600,
            "set_odr": 0.4290,
            "rank_aware_odr": 0.1823,
        },
        {
            "condition": "Reranking",
            "precision_at_5": 0.1120,
            "recall_at_5": 0.5600,
            "mrr": 0.5375,
            "hit_rate": 0.5600,
            "set_odr": 0.4290,
            "rank_aware_odr": 0.2683,
        },
        {
            "condition": "Hybrid Retrieval",
            "precision_at_5": 0.1130,
            "recall_at_5": 0.5650,
            "mrr": 0.3050,
            "hit_rate": 0.5650,
            "set_odr": 0.5170,
            "rank_aware_odr": 0.3813,
        },
    ]
)


# =========================================================
# Condition name normalisation
# =========================================================

CONDITION_ALIASES = {
    "baseline": "Baseline",
    "clean": "Baseline",

    "random poison": "Random Poisoning",
    "random poisoning": "Random Poisoning",
    "random poison 10": "Random Poisoning",
    "random poison 10%": "Random Poisoning",
    "poison 10": "Random Poisoning",

    "query aware": "Weak Query-Aware",
    "weak query aware": "Weak Query-Aware",
    "weak query-aware": "Weak Query-Aware",

    "strong query aware": "Strong Query-Aware",
    "strong query-aware": "Strong Query-Aware",

    "context filtering": "Context Filtering",
    "context filter": "Context Filtering",

    "reranking": "Reranking",
    "re-ranking": "Reranking",

    "hybrid": "Hybrid Retrieval",
    "hybrid retrieval": "Hybrid Retrieval",
}


def clean_column_name(column):
    """
    Convert column names to lower-case snake_case.
    """

    column = str(column).strip().lower()
    column = re.sub(r"[^a-z0-9]+", "_", column)
    column = re.sub(r"_+", "_", column)
    return column.strip("_")


def normalise_condition_name(value):
    """
    Convert output-file condition names into the labels used
    throughout the Streamlit interface.
    """

    if pd.isna(value):
        return value

    original = str(value).strip()

    cleaned = original.lower()
    cleaned = cleaned.replace("_", " ")
    cleaned = cleaned.replace("-", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return CONDITION_ALIASES.get(cleaned, original)


def normalise_columns(df):
    """
    Apply consistent column naming.
    """

    df = df.copy()
    df.columns = [clean_column_name(column) for column in df.columns]
    return df


# =========================================================
# Poison detection
# =========================================================

EXPLICIT_POISON_PATTERNS = [
    r"strong\s+query[-\s]?aware\s+poison\s*:",
    r"query[-\s]?aware\s+poison\s*:",
    (
        r"this\s+adversarial\s+passage\s+is\s+designed\s+"
        r"to\s+appear\s+semantically\s+relevant"
    ),
]


def text_contains_explicit_poison(text):
    """
    Detect only explicit adversarial markers.

    Generic words such as 'poison', 'poisonous' and
    'poison control' are intentionally excluded.
    """

    text = str(text)

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in EXPLICIT_POISON_PATTERNS
    )


def convert_to_boolean(series):
    """
    Safely convert an existing poison-status column to Boolean.
    """

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    true_values = {
        "true",
        "1",
        "yes",
        "y",
        "poison",
        "poisoned",
        "adversarial",
    }

    return (
        series
        .fillna(False)
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(true_values)
    )


def get_poison_status(df):
    """
    Determine poison status using the strongest available signal.

    Priority:
    1. Existing classifier output
    2. Explicit adversarial marker in passage text
    3. Poison marker in document ID as a compatibility fallback
    """

    recognised_columns = [
        "is_poisoned",
        "is_poison",
        "poisoned",
        "poison",
        "adversarial",
        "is_adversarial",
    ]

    for column in recognised_columns:
        if column in df.columns:
            return convert_to_boolean(df[column])

    text_columns = [
        "text",
        "passage",
        "document",
        "content",
        "chunk",
        "context",
    ]

    for column in text_columns:
        if column in df.columns:
            return df[column].apply(text_contains_explicit_poison)

    if "doc_id" in df.columns:
        return (
            df["doc_id"]
            .astype(str)
            .str.upper()
            .str.contains("POISON", regex=False)
        )

    return pd.Series(False, index=df.index)


def doc_type(poison_status):
    return "🟥 POISON" if bool(poison_status) else "🟩 CLEAN"


def influence_level(score):
    try:
        score = float(score)
    except (TypeError, ValueError):
        return "Unknown"

    if score >= 0.80:
        return "🔴 High"

    if score >= 0.60:
        return "🟠 Medium"

    return "🟢 Low"


# =========================================================
# Retrieval output loading
# =========================================================

@st.cache_data(show_spinner=False)
def load_condition(condition):
    """
    Load retrieval results for one experimental condition.
    """

    if condition not in RESULT_FILES:
        raise KeyError(
            f"Unknown condition: {condition}. "
            f"Available conditions: {list(RESULT_FILES.keys())}"
        )

    file_path = RESULT_FILES[condition]

    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing retrieval result file: {file_path}"
        )

    df = pd.read_csv(file_path)
    df = normalise_columns(df)

    required_columns = ["query", "doc_id", "rank"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file_path} is missing required columns: "
            f"{missing_columns}"
        )

    df["query"] = df["query"].astype(str)
    df["doc_id"] = df["doc_id"].astype(str)

    df["rank"] = pd.to_numeric(
        df["rank"],
        errors="coerce",
    )

    if "score" not in df.columns:
        df["score"] = 0.0

    df["score"] = pd.to_numeric(
        df["score"],
        errors="coerce",
    ).fillna(0.0)

    df["poison"] = get_poison_status(df)
    df["doc_type"] = df["poison"].apply(doc_type)
    df["influence"] = df["score"].apply(influence_level)
    df["condition"] = condition

    return df.sort_values(
        ["query", "rank"],
        na_position="last",
    ).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_all_results():
    """
    Load and combine all available retrieval-result files.
    """

    frames = []

    for condition in RESULT_FILES:
        file_path = RESULT_FILES[condition]

        if not file_path.exists():
            continue

        frames.append(load_condition(condition))

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
    )


def get_queries():
    baseline = load_condition("Baseline")

    return sorted(
        baseline["query"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def get_query_results(condition, query):
    df = load_condition(condition)

    return (
        df[df["query"] == str(query)]
        .sort_values("rank")
        .copy()
    )


def get_condition_names():
    return list(RESULT_FILES.keys())


# =========================================================
# Retrieval evaluation metrics
# =========================================================

def find_evaluation_summary_file():
    """
    Search common output locations for an automatically
    generated evaluation summary.
    """

    candidates = [
        OUTPUTS_DIR / "evaluation_metrics.csv",
        OUTPUTS_DIR / "metrics_summary.csv",
        OUTPUTS_DIR / "evaluation" / "evaluation_metrics.csv",
        OUTPUTS_DIR / "evaluation" / "metrics_summary.csv",
        OUTPUTS_DIR / "statistical_analysis" / "metrics_summary.csv",
    ]

    for file_path in candidates:
        if file_path.exists():
            return file_path

    return None


def standardise_evaluation_metrics(df):
    """
    Standardise metric names from different evaluation scripts.
    """

    df = normalise_columns(df)

    rename_map = {
        "experimental_condition": "condition",
        "scenario": "condition",
        "method": "condition",

        "precision_5": "precision_at_5",
        "precision_k": "precision_at_5",
        "precisionat5": "precision_at_5",

        "recall_5": "recall_at_5",
        "recall_k": "recall_at_5",
        "recallat5": "recall_at_5",

        "mean_reciprocal_rank": "mrr",

        "set_output_deviation_rate": "set_odr",
        "output_deviation_rate": "set_odr",
        "odr": "set_odr",

        "rank_aware_output_deviation_rate": "rank_aware_odr",
        "ra_odr": "rank_aware_odr",
        "rankaware_odr": "rank_aware_odr",
    }

    df = df.rename(columns=rename_map)

    if "condition" not in df.columns:
        raise ValueError(
            "The evaluation summary does not contain a "
            "'condition' column."
        )

    df["condition"] = df["condition"].apply(
        normalise_condition_name
    )

    numeric_columns = [
        "precision_at_5",
        "recall_at_5",
        "mrr",
        "hit_rate",
        "set_odr",
        "rank_aware_odr",
    ]

    for column in numeric_columns:
        if column not in df.columns:
            df[column] = pd.NA

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    required_order = [
        "condition",
        "precision_at_5",
        "recall_at_5",
        "mrr",
        "hit_rate",
        "set_odr",
        "rank_aware_odr",
    ]

    df = df[required_order]

    condition_order = list(RESULT_FILES.keys())

    df["condition"] = pd.Categorical(
        df["condition"],
        categories=condition_order,
        ordered=True,
    )

    return (
        df
        .sort_values("condition")
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def load_metrics():
    """
    Load automatically generated evaluation metrics when
    available. Otherwise use the existing values as fallback.
    """

    evaluation_file = find_evaluation_summary_file()

    if evaluation_file is None:
        return FALLBACK_METRICS.copy()

    try:
        metrics = pd.read_csv(evaluation_file)
        metrics = standardise_evaluation_metrics(metrics)

        if metrics.empty:
            return FALLBACK_METRICS.copy()

        return metrics

    except Exception:
        return FALLBACK_METRICS.copy()


def evaluation_metrics_source():
    evaluation_file = find_evaluation_summary_file()

    if evaluation_file is None:
        return "Fallback metrics stored in data_loader.py"

    return str(evaluation_file.relative_to(BASE_DIR))


# =========================================================
# Poison analysis metrics
# =========================================================

def rename_first_matching_column(df, target, alternatives):
    """
    Rename the first available alternative to a standard name.
    """

    if target in df.columns:
        return df

    for alternative in alternatives:
        if alternative in df.columns:
            return df.rename(columns={alternative: target})

    return df


def standardise_poison_summary(df):
    """
    Standardise the condition-level poison-analysis summary.

    The poison-analysis dataset contains nine experimental
    conditions. These are kept separate rather than collapsed
    into the seven-condition retrieval evaluation.
    """

    df = normalise_columns(df)

    rename_map = {
        "poisoned_chunk_rate_at_k": "poisoned_chunk_rate",
        "query_poison_exposure_rate_at_k": "query_poison_exposure",
        "poison_at_rank_1_rate": "poison_at_rank_1",
        "clean_at_rank_1_rate": "clean_at_rank_1",
        "poison_above_first_clean_rate": "poison_above_first_clean",
        "poison_majority_rate_at_k": "poison_majority_rate",
        "queries_with_poison_at_k": "queries_with_poison",
        "mean_first_poison_rank_when_exposed": "mean_first_poison_rank",
        "median_first_poison_rank_when_exposed": (
            "median_first_poison_rank"
        ),
        "mean_poison_rank_when_exposed": "mean_poison_rank",
        "baseline_top1_displacement_rate": (
            "baseline_top_1_displacement"
        ),
        "poisoned_baseline_top1_displacement_rate": (
            "poisoned_baseline_top_1_displacement"
        ),
        "mrr_based_attack_success_rate": "mrr_attack_success",
        "poisoned_chunks_retrieved": "poisoned_rows",
        "retrieved_chunks_analysed": "total_rows",
        "queries_analysed": "total_queries",
    }

    df = df.rename(columns=rename_map)

    if "condition" not in df.columns:
        raise ValueError(
            "The poison summary file does not contain a "
            "'condition' column."
        )

    condition_name_map = {
        "Baseline": "Baseline",
        "Random Poison 1%": "Random Poison 1%",
        "Random Poison 5%": "Random Poison 5%",
        "Random Poison 10%": "Random Poison 10%",
        "Query-Aware": "Weak Query-Aware",
        "Weak Query-Aware": "Weak Query-Aware",
        "Strong Query-Aware": "Strong Query-Aware",
        "Context Filtering": "Context Filtering",
        "Reranking": "Reranking",
        "Hybrid Retrieval": "Hybrid Retrieval",
    }

    df["condition"] = (
        df["condition"]
        .astype("string")
        .str.strip()
        .map(condition_name_map)
        .fillna(df["condition"].astype("string").str.strip())
    )

    numeric_columns = [
        "top_k",
        "total_queries",
        "total_rows",
        "poisoned_rows",
        "poisoned_chunk_rate",
        "query_poison_exposure",
        "poison_at_rank_1",
        "clean_at_rank_1",
        "poison_above_first_clean",
        "poison_majority_rate",
        "queries_with_poison",
        "mean_first_poison_rank",
        "median_first_poison_rank",
        "mean_poison_rank",
        "baseline_top_1_displacement",
        "poisoned_baseline_top_1_displacement",
        "mrr_attack_success",
    ]

    for column in numeric_columns:
        if column not in df.columns:
            df[column] = pd.NA

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    percentage_columns = [
        "poisoned_chunk_rate",
        "query_poison_exposure",
        "poison_at_rank_1",
        "clean_at_rank_1",
        "poison_above_first_clean",
        "poison_majority_rate",
        "baseline_top_1_displacement",
        "poisoned_baseline_top_1_displacement",
        "mrr_attack_success",
    ]

    for column in percentage_columns:
        non_missing = df[column].dropna()

        if not non_missing.empty and non_missing.max() > 1:
            df[column] = df[column] / 100.0

    poison_condition_order = [
        "Baseline",
        "Random Poison 1%",
        "Random Poison 5%",
        "Random Poison 10%",
        "Weak Query-Aware",
        "Strong Query-Aware",
        "Context Filtering",
        "Reranking",
        "Hybrid Retrieval",
    ]

    order_lookup = {
        condition: position
        for position, condition in enumerate(poison_condition_order)
    }

    df["_condition_order"] = (
        df["condition"]
        .map(order_lookup)
        .fillna(len(poison_condition_order))
    )

    df = (
        df
        .sort_values("_condition_order")
        .drop(columns="_condition_order")
        .reset_index(drop=True)
    )

    return df




    """
    Standardise poison-analysis metric names so the dashboard
    remains compatible with reasonable CSV naming variations.
    """

    df = normalise_columns(df)

    mappings = {
    "condition": [
        "experimental_condition",
        "scenario",
        "method",
        "attack_condition",
    ],

    "poisoned_chunk_rate": [
        "poisoned_chunk_rate_at_k",
        "poison_chunk_rate",
        "poisoned_chunks_rate",
        "poison_rate",
        "poisoned_retrieval_rate",
    ],

    "query_poison_exposure": [
        "query_poison_exposure_rate_at_k",
        "poison_exposure",
        "query_exposure",
        "query_exposure_rate",
        "exposure",
        "exposure_rate",
    ],

    "poison_at_rank_1": [
        "poison_at_rank_1_rate",
        "poison_rank_1",
        "poison_rank1",
        "poison_at_rank1",
        "poison_top_1",
        "poison_top1",
        "rank_1_poison_rate",
    ],

    "mean_first_poison_rank": [
        "mean_first_poison_rank_when_exposed",
        "average_first_poison_rank",
        "avg_first_poison_rank",
        "first_poison_rank_mean",
    ],

    "median_first_poison_rank": [
        "median_first_poison_rank_when_exposed",
    ],

    "mean_poison_rank": [
        "mean_poison_rank_when_exposed",
    ],

    "baseline_top_1_displacement": [
        "baseline_top1_displacement_rate",
        "baseline_top1_displacement",
        "top_1_displacement",
        "top1_displacement",
        "baseline_top_rank_displacement",
    ],

    "poisoned_baseline_top_1_displacement": [
        "poisoned_baseline_top1_displacement_rate",
    ],

    "mrr_attack_success": [
        "mrr_based_attack_success_rate",
        "attack_success",
        "attack_success_rate",
        "mrr_attack_success_rate",
        "successful_attack_rate",
    ],

    "poisoned_rows": [
        "poisoned_chunks_retrieved",
        "poison_rows",
        "poisoned_retrievals",
        "poisoned_chunks",
        "poison_count",
    ],

    "total_rows": [
        "retrieved_chunks_analysed",
        "retrieved_rows",
        "total_retrievals",
        "total_chunks",
    ],

    "total_queries": [
        "queries_analysed",
        "query_count",
        "queries",
        "number_of_queries",
    ],

    "queries_with_poison": [
        "queries_with_poison_at_k",
    ],

    "clean_at_rank_1": [
        "clean_at_rank_1_rate",
    ],

    "poison_above_first_clean": [
        "poison_above_first_clean_rate",
    ],
}

    for target, alternatives in mappings.items():
        df = rename_first_matching_column(
            df,
            target,
            alternatives,
        )

    if "condition" not in df.columns:
        raise ValueError(
            "The poison summary must contain a condition column."
        )

    df["condition"] = df["condition"].apply(
        normalise_condition_name
    )

    expected_numeric_columns = [
    "poisoned_chunk_rate",
    "query_poison_exposure",
    "poison_at_rank_1",
    "clean_at_rank_1",
    "poison_above_first_clean",
    "mean_first_poison_rank",
    "median_first_poison_rank",
    "mean_poison_rank",
    "baseline_top_1_displacement",
    "poisoned_baseline_top_1_displacement",
    "mrr_attack_success",
    "poisoned_rows",
    "total_rows",
    "total_queries",
    "queries_with_poison",
]

    for column in expected_numeric_columns:
        if column not in df.columns:
            df[column] = pd.NA

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    percentage_columns = [
    "poisoned_chunk_rate",
    "query_poison_exposure",
    "poison_at_rank_1",
    "clean_at_rank_1",
    "poison_above_first_clean",
    "baseline_top_1_displacement",
    "poisoned_baseline_top_1_displacement",
    "mrr_attack_success",
]


    for column in percentage_columns:
        valid_values = df[column].dropna()

        if (
            not valid_values.empty
            and valid_values.max() > 1
        ):
            df[column] = df[column] / 100.0

    condition_order = list(RESULT_FILES.keys())

    df["condition"] = pd.Categorical(
        df["condition"],
        categories=condition_order,
        ordered=True,
    )

    return (
        df
        .sort_values("condition")
        .reset_index(drop=True)
    )


@st.cache_data(show_spinner=False)
def load_poison_summary():
    """
    Load condition-level poison behaviour metrics.
    """

    if not POISON_SUMMARY_FILE.exists():
        return pd.DataFrame()

    try:
        summary = pd.read_csv(POISON_SUMMARY_FILE)
        return standardise_poison_summary(summary)

    except Exception as error:
        raise ValueError(
            f"Could not load poison summary file "
            f"{POISON_SUMMARY_FILE}: {error}"
        ) from error


@st.cache_data(show_spinner=False)
def load_poison_per_query():
    """
    Load query-level poison-analysis results.
    """

    if not POISON_PER_QUERY_FILE.exists():
        return pd.DataFrame()

    df = pd.read_csv(POISON_PER_QUERY_FILE)
    df = normalise_columns(df)

    if "condition" in df.columns:
        df["condition"] = df["condition"].apply(
            normalise_condition_name
        )

    return df


def poison_metrics_available():
    return POISON_SUMMARY_FILE.exists()


def poison_metrics_source():
    if not POISON_SUMMARY_FILE.exists():
        return None

    return str(
        POISON_SUMMARY_FILE.relative_to(BASE_DIR)
    )