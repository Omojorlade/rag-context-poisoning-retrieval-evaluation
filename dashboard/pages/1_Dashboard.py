import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components


from data_loader import (
    get_queries,
    load_metrics,
    load_poison_summary,
)

from styles import (
    CONDITION_COLORS,
    apply_global_styles,
)


# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="Dashboard Overview",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    apply_global_styles(),
    unsafe_allow_html=True,
)

# =========================================================
# Force all interface text to true black
# =========================================================

st.markdown(
    """
    <style>
    .stApp,
    .stApp p,
    .stApp span,
    .stApp label,
    .stApp li,
    .stApp h1,
    .stApp h2,
    .stApp h3,
    .stApp h4,
    .stApp h5,
    .stApp h6 {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] *,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] *,
    [data-testid="stAlert"],
    [data-testid="stAlert"] *,
    [data-testid="stExpander"],
    [data-testid="stExpander"] *,
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] *,
    [data-testid="stSidebarNav"],
    [data-testid="stSidebarNav"] *,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    button[data-baseweb="tab"],
    button[data-baseweb="tab"] *,
    [data-baseweb="tab-list"],
    [data-baseweb="tab-list"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    [data-testid="stTable"],
    [data-testid="stTable"] *,
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] *,
    table,
    table th,
    table td {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📊 Dashboard Overview")

st.caption(
    "Summary of retrieval performance, poisoning impact, and "
    "mitigation effectiveness across the principal experimental "
    "conditions."
)


# =========================================================
# Load and validate data
# =========================================================

try:
    metrics = load_metrics()

except Exception as error:
    st.error(
        "The retrieval evaluation metrics could not be loaded."
    )
    st.exception(error)
    st.stop()


if metrics.empty:
    st.warning(
        "No retrieval evaluation metrics are available."
    )
    st.stop()


metrics = metrics.copy()

metrics["condition"] = (
    metrics["condition"]
    .astype("string")
    .fillna("Unknown")
)

metrics = metrics[
    metrics["condition"] != "Unknown"
].reset_index(drop=True)


numeric_columns = [
    "precision_at_5",
    "recall_at_5",
    "mrr",
    "hit_rate",
    "set_odr",
    "rank_aware_odr",
]

for column in numeric_columns:
    if column not in metrics.columns:
        metrics[column] = np.nan

    metrics[column] = pd.to_numeric(
        metrics[column],
        errors="coerce",
    )


# =========================================================
# Helper functions
# =========================================================

def get_condition_colour(condition):
    return CONDITION_COLORS.get(
        str(condition),
        "#64748b",
    )


def percentage_text(value):
    if pd.isna(value):
        return "N/A"

    return f"{float(value) * 100:.1f}%"


def decimal_text(value, digits=3):
    if pd.isna(value):
        return "N/A"

    return f"{float(value):.{digits}f}"


def metric_value(condition, column):
    matching_rows = metrics[
        metrics["condition"] == condition
    ]

    if matching_rows.empty:
        return np.nan

    return matching_rows.iloc[0].get(
        column,
        np.nan,
    )


def best_available_condition(
    conditions,
    column,
    highest=True,
):
    comparison = metrics[
        metrics["condition"].isin(conditions)
    ].copy()

    if comparison.empty:
        return "Unavailable", np.nan

    comparison[column] = pd.to_numeric(
        comparison[column],
        errors="coerce",
    )

    comparison = comparison.dropna(
        subset=[column]
    )

    if comparison.empty:
        return "Unavailable", np.nan

    if highest:
        row = comparison.loc[
            comparison[column].idxmax()
        ]
    else:
        row = comparison.loc[
            comparison[column].idxmin()
        ]

    return (
        str(row["condition"]),
        float(row[column]),
    )


# =========================================================
# Dynamic dashboard summaries
# =========================================================

try:
    query_count = len(get_queries())

except Exception:
    query_count = 200


try:
    poison_summary = load_poison_summary()

    condition_count = int(
        poison_summary["condition"]
        .dropna()
        .astype(str)
        .nunique()
    )

except Exception:
    condition_count = int(
        metrics["condition"]
        .dropna()
        .astype(str)
        .nunique()
    )


attack_conditions = [
    "Random Poisoning",
    "Weak Query-Aware",
    "Strong Query-Aware",
]


mitigation_conditions = [
    "Context Filtering",
    "Reranking",
    "Hybrid Retrieval",
]


strongest_attack, strongest_attack_mrr = (
    best_available_condition(
        attack_conditions,
        "mrr",
        highest=False,
    )
)


best_mitigation, best_mitigation_mrr = (
    best_available_condition(
        mitigation_conditions,
        "mrr",
        highest=True,
    )
)


highest_ra_row = (
    metrics
    .dropna(subset=["rank_aware_odr"])
    .sort_values(
        "rank_aware_odr",
        ascending=False,
    )
)

if highest_ra_row.empty:
    highest_ra_condition = "Unavailable"
    highest_ra_value = np.nan

else:
    highest_ra_condition = str(
        highest_ra_row.iloc[0]["condition"]
    )

    highest_ra_value = float(
        highest_ra_row.iloc[0][
            "rank_aware_odr"
        ]
    )


# =========================================================
# Dynamic summary cards
# =========================================================

cards_html = f"""
<div style="
    display:grid;
    grid-template-columns:repeat(4, minmax(0, 1fr));
    gap:18px;
    margin-top:20px;
    margin-bottom:20px;
    font-family:Arial, sans-serif;
">

    <div style="
        background:#eff6ff;
        padding:20px;
        border-radius:14px;
        border-left:7px solid #1f77b4;
    ">
        <p style="
            font-size:15px;
            color:#000000;
            margin:0 0 8px 0;
        ">
            Evaluated Queries
        </p>

        <h2 style="
            font-size:34px;
            margin:0;
            color:#000000;
        ">
            {query_count}
        </h2>
    </div>

    <div style="
        background:#f8fafc;
        padding:20px;
        border-radius:14px;
        border-left:7px solid #64748b;
    ">
        <p style="
            font-size:15px;
            color:#000000;
            margin:0 0 8px 0;
        ">
            Experimental Conditions
        </p>

        <h2 style="
            font-size:34px;
            margin:0;
            color:#000000;
        ">
            {condition_count}
        </h2>
    </div>

    <div style="
        background:#f0fdf4;
        padding:20px;
        border-radius:14px;
        border-left:7px solid #2ca02c;
    ">
        <p style="
            font-size:15px;
            color:#000000;
            margin:0 0 8px 0;
        ">
            Best Mitigation
        </p>

        <h2 style="
            font-size:24px;
            margin:0 0 6px 0;
            color:#000000;
        ">
            {best_mitigation}
        </h2>

        <p style="
            font-size:14px;
            color:#000000;
            margin:0;
        ">
            MRR: {decimal_text(best_mitigation_mrr, 4)}
        </p>
    </div>

    <div style="
        background:#fff1f2;
        padding:20px;
        border-radius:14px;
        border-left:7px solid #d62728;
    ">
        <p style="
            font-size:15px;
            color:#000000;
            margin:0 0 8px 0;
        ">
            Strongest Attack
        </p>

        <h2 style="
            font-size:24px;
            margin:0 0 6px 0;
            color:#000000;
        ">
            {strongest_attack}
        </h2>

        <p style="
            font-size:14px;
            color:#000000;
            margin:0;
        ">
            MRR: {decimal_text(strongest_attack_mrr, 4)}
        </p>
    </div>

</div>
"""


components.html(
    cards_html,
    height=185,
)


# =========================================================
# Executive interpretation
# =========================================================

st.subheader("Executive Summary")

summary_col1, summary_col2 = st.columns(2)

with summary_col1:
    st.success(
        f"**Best retrieval recovery:** {best_mitigation} "
        f"recorded the highest mitigation MRR of "
        f"**{decimal_text(best_mitigation_mrr, 4)}**."
    )

    st.error(
        f"**Strongest retrieval degradation:** "
        f"{strongest_attack} recorded the lowest attack-condition "
        f"MRR of **{decimal_text(strongest_attack_mrr, 4)}**."
    )


with summary_col2:
    st.warning(
        f"**Highest rank-aware deviation:** "
        f"{highest_ra_condition} recorded an RA-ODR of "
        f"**{percentage_text(highest_ra_value)}**."
    )

    baseline_mrr = metric_value(
        "Baseline",
        "mrr",
    )

    st.info(
        f"**Baseline reference:** the clean retrieval condition "
        f"recorded an MRR of "
        f"**{decimal_text(baseline_mrr, 4)}**."
    )


st.divider()


# =========================================================
# Metric table
# =========================================================

with st.expander(
    "View Complete Retrieval Metric Table"
):
    display_metrics = metrics.copy()

    display_metrics = display_metrics.rename(
        columns={
            "condition": "Condition",
            "precision_at_5": "Precision@5",
            "recall_at_5": "Recall@5",
            "mrr": "MRR",
            "hit_rate": "Hit Rate",
            "set_odr": "Set ODR",
            "rank_aware_odr": "RA-ODR",
        }
    )

    display_metrics = display_metrics.copy()

    for numeric_column in [
        "Precision@5",
        "Recall@5",
        "MRR",
        "Hit Rate",
        "Set ODR",
        "RA-ODR",
    ]:
        if numeric_column in display_metrics.columns:
            display_metrics[numeric_column] = (
                pd.to_numeric(
                    display_metrics[numeric_column],
                    errors="coerce",
                )
                .map(
                    lambda value: (
                        ""
                        if pd.isna(value)
                        else f"{value:.4f}"
                    )
                )
            )

    st.table(display_metrics)


# =========================================================
# Mean Reciprocal Rank bar chart
# =========================================================

st.subheader(
    "Mean Reciprocal Rank Across Conditions"
)

mrr_plot = metrics.dropna(
    subset=["mrr"]
).copy()


if mrr_plot.empty:
    st.warning(
        "No MRR values are available."
    )

else:
    mrr_colours = [
        get_condition_colour(condition)
        for condition in mrr_plot["condition"]
    ]

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    bars = ax.bar(
        mrr_plot["condition"].tolist(),
        mrr_plot["mrr"].tolist(),
        color=mrr_colours,
    )

    maximum_mrr = float(
        mrr_plot["mrr"].max()
    )

    ax.set_ylabel(
        "Mean Reciprocal Rank"
    )

    ax.set_xlabel(
        "Experimental Condition"
    )

    ax.set_ylim(
        0,
        max(0.65, maximum_mrr * 1.18),
    )

    ax.set_title(
        "Mean Reciprocal Rank Comparison"
    )

    ax.title.set_color("#000000")
    ax.xaxis.label.set_color("#000000")
    ax.yaxis.label.set_color("#000000")

    ax.tick_params(
        axis="both",
        colors="#000000",
    )

    for label in ax.get_xticklabels():
        label.set_color("#000000")

    for label in ax.get_yticklabels():
        label.set_color("#000000")

    ax.grid(
        axis="y",
        alpha=0.20,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{value:.4f}"
            for value in mrr_plot["mrr"]
        ],
        padding=3,
        fontsize=9,
        color="#000000",
    )

    plt.xticks(
        rotation=30,
        ha="right",
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)


st.info(
    "MRR reflects how highly the first relevant passage was ranked. "
    "Higher values indicate stronger retrieval performance."
)


st.divider()


# =========================================================
# Visual analysis tabs
# =========================================================

tab1, tab2 = st.tabs(
    [
        "All-Metrics Heatmap",
        "Attack vs Mitigation",
    ]
)


# =========================================================
# All-metrics heatmap
# =========================================================

with tab1:
    st.subheader(
        "Retrieval Metrics Heatmap"
    )

    heatmap_columns = [
        "precision_at_5",
        "recall_at_5",
        "mrr",
        "set_odr",
        "rank_aware_odr",
    ]

    heatmap_labels = [
        "Precision@5",
        "Recall@5",
        "MRR",
        "Set ODR",
        "RA-ODR",
    ]

    heatmap_df = metrics[
        ["condition"] + heatmap_columns
    ].copy()

    heatmap_values = (
        heatmap_df[heatmap_columns]
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .fillna(0)
        .to_numpy(dtype=float)
    )


    if heatmap_values.size == 0:
        st.warning(
            "No retrieval values are available for the heatmap."
        )

    else:
        fig, ax = plt.subplots(
            figsize=(11, 6)
        )

        image = ax.imshow(
            heatmap_values,
            aspect="auto",
            vmin=0,
            vmax=1,
        )

        ax.set_xticks(
            np.arange(
                len(heatmap_labels)
            )
        )

        ax.set_xticklabels(
            heatmap_labels,
            rotation=25,
            ha="right",
        )

        ax.set_yticks(
            np.arange(
                len(heatmap_df)
            )
        )

        ax.set_yticklabels(
            heatmap_df["condition"].tolist()
        )

        ax.set_title(
            "Retrieval Evaluation Metrics by Condition"
        )

        ax.title.set_color("#000000")
        ax.tick_params(
            axis="both",
            colors="#000000",
        )

        for label in ax.get_xticklabels():
            label.set_color("#000000")

        for label in ax.get_yticklabels():
            label.set_color("#000000")

        for row_index in range(
            heatmap_values.shape[0]
        ):
            for column_index in range(
                heatmap_values.shape[1]
            ):
                value = heatmap_values[
                    row_index,
                    column_index,
                ]

                label = f"{value:.3f}"

                text_colour = "#000000"

                ax.text(
                    column_index,
                    row_index,
                    label,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=text_colour,
                )

        colour_bar = fig.colorbar(
            image,
            ax=ax,
        )

        colour_bar.set_label(
            "Metric value"
        )

        colour_bar.ax.yaxis.label.set_color("#000000")
        colour_bar.ax.tick_params(
            colors="#000000"
        )

        for label in colour_bar.ax.get_yticklabels():
            label.set_color("#000000")

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    st.info(
        "The heatmap provides a consolidated comparison of retrieval "
        "quality and output deviation. Precision, recall, and MRR are "
        "better when higher; ODR measures indicate greater deviation "
        "when higher."
    )


# =========================================================
# Grouped attack-versus-mitigation chart
# =========================================================

with tab2:
    st.subheader(
        "Strong Attack Versus Mitigation Outcomes"
    )

    comparison_order = [
        "Strong Query-Aware",
        "Context Filtering",
        "Reranking",
        "Hybrid Retrieval",
    ]

    comparison_df = (
        metrics[
            metrics["condition"].isin(
                comparison_order
            )
        ]
        .set_index("condition")
        .reindex(comparison_order)
        .reset_index()
    )

    comparison_df = comparison_df.dropna(
        subset=["condition"]
    )


    if comparison_df.empty:
        st.warning(
            "The required attack and mitigation conditions "
            "are unavailable."
        )

    else:
        mrr_values = pd.to_numeric(
            comparison_df["mrr"],
            errors="coerce",
        ).fillna(0).to_numpy()

        set_odr_values = pd.to_numeric(
            comparison_df["set_odr"],
            errors="coerce",
        ).fillna(0).to_numpy()

        rank_odr_values = pd.to_numeric(
            comparison_df["rank_aware_odr"],
            errors="coerce",
        ).fillna(0).to_numpy()

        x_positions = np.arange(
            len(comparison_df)
        )

        width = 0.24

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        bars_mrr = ax.bar(
            x_positions - width,
            mrr_values,
            width,
            label="MRR",
        )

        bars_set = ax.bar(
            x_positions,
            set_odr_values,
            width,
            label="Set ODR",
        )

        bars_rank = ax.bar(
            x_positions + width,
            rank_odr_values,
            width,
            label="RA-ODR",
        )

        ax.set_xticks(
            x_positions
        )

        ax.set_xticklabels(
            comparison_df[
                "condition"
            ].tolist(),
            rotation=20,
            ha="right",
        )

        ax.set_title(
            "Strong Attack Compared with Mitigation Strategies"
        )

        ax.set_xlabel(
            "Experimental Condition"
        )

        ax.set_ylabel(
            "Metric value"
        )

        ax.title.set_color("#000000")
        ax.xaxis.label.set_color("#000000")
        ax.yaxis.label.set_color("#000000")

        ax.tick_params(
            axis="both",
            colors="#000000",
        )

        for label in ax.get_xticklabels():
            label.set_color("#000000")

        for label in ax.get_yticklabels():
            label.set_color("#000000")

        ax.set_ylim(
            0,
            max(
                0.65,
                float(
                    max(
                        mrr_values.max(),
                        set_odr_values.max(),
                        rank_odr_values.max(),
                    )
                ) * 1.20,
            ),
        )

        ax.grid(
            axis="y",
            alpha=0.20,
        )

        legend = ax.legend()

        for legend_text in legend.get_texts():
            legend_text.set_color("#000000")

        ax.bar_label(
            bars_mrr,
            labels=[
                f"{value:.3f}"
                for value in mrr_values
            ],
            padding=2,
            fontsize=8,
            color="#000000",
        )

        ax.bar_label(
            bars_set,
            labels=[
                f"{value:.3f}"
                for value in set_odr_values
            ],
            padding=2,
            fontsize=8,
            color="#000000",
        )

        ax.bar_label(
            bars_rank,
            labels=[
                f"{value:.3f}"
                for value in rank_odr_values
            ],
            padding=2,
            fontsize=8,
            color="#000000",
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


    st.info(
        "The grouped comparison shows the relationship between "
        "retrieval quality and deviation. Context filtering restores "
        "MRR most effectively, while hybrid retrieval retains high "
        "output and ranking deviation."
    )


# =========================================================
# Key findings
# =========================================================

st.divider()

st.subheader(
    "Key Findings"
)

strong_mrr = metric_value(
    "Strong Query-Aware",
    "mrr",
)

context_mrr = metric_value(
    "Context Filtering",
    "mrr",
)

reranking_mrr = metric_value(
    "Reranking",
    "mrr",
)

hybrid_mrr = metric_value(
    "Hybrid Retrieval",
    "mrr",
)


finding_col1, finding_col2 = st.columns(2)

with finding_col1:
    st.error(
        f"**Strong query-aware poisoning** reduced MRR to "
        f"**{decimal_text(strong_mrr, 4)}**, demonstrating greater "
        f"retrieval disruption than the weaker attack conditions."
    )

    st.success(
        f"**Context filtering** restored MRR to "
        f"**{decimal_text(context_mrr, 4)}**, making it the most "
        f"effective mitigation in the principal retrieval evaluation."
    )


with finding_col2:
    st.info(
        f"**Reranking** achieved an MRR of "
        f"**{decimal_text(reranking_mrr, 4)}**, showing substantial "
        f"recovery without completely eliminating adversarial "
        f"exposure."
    )

    st.warning(
        f"**Hybrid retrieval** recorded an MRR of "
        f"**{decimal_text(hybrid_mrr, 4)}** and the highest RA-ODR, "
        f"indicating that combining retrieval approaches did not "
        f"automatically improve adversarial robustness."
    )