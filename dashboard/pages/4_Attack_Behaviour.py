import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data_loader import (
    load_poison_summary,
    poison_metrics_available,
    poison_metrics_source,
)

from styles import (
    CONDITION_COLORS,
    apply_global_styles,
)


# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="Attack Behaviour Analysis",
    page_icon="🧪",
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
    .stApp div,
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
    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] span {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    button[data-baseweb="tab"],
    button[data-baseweb="tab"] *,
    [data-baseweb="tab-list"] *,
    [data-testid="stAlert"],
    [data-testid="stAlert"] *,
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] *,
    [data-testid="stTable"],
    [data-testid="stTable"] *,
    [data-testid="stExpander"],
    [data-testid="stExpander"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] a,
    [data-testid="stSidebarNav"] p,
    [data-testid="stSidebarNav"] span,
    [data-testid="stSidebarNav"] a {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧪 Attack Behaviour Analysis")

st.caption(
    "Condition-level analysis of poison exposure, rank dominance, "
    "retrieval displacement, and attack success."
)


# =========================================================
# Condition colours
# =========================================================

ATTACK_COLOURS = {
    "Baseline": CONDITION_COLORS.get("Baseline", "#1f77b4"),
    "Random Poison 1%": "#bdbdbd",
    "Random Poison 5%": "#969696",
    "Random Poison 10%": "#636363",
    "Weak Query-Aware": CONDITION_COLORS.get(
        "Weak Query-Aware",
        "#f2c94c",
    ),
    "Strong Query-Aware": CONDITION_COLORS.get(
        "Strong Query-Aware",
        "#d62728",
    ),
    "Context Filtering": CONDITION_COLORS.get(
        "Context Filtering",
        "#2ca02c",
    ),
    "Reranking": CONDITION_COLORS.get(
        "Reranking",
        "#ff7f0e",
    ),
    "Hybrid Retrieval": CONDITION_COLORS.get(
        "Hybrid Retrieval",
        "#9467bd",
    ),
}


# =========================================================
# Load data
# =========================================================

if not poison_metrics_available():
    st.error(
        "The poison metrics summary file was not found."
    )

    st.code(
        "outputs/poison_analysis/poison_metrics_summary.csv",
        language="text",
    )

    st.info(
        "Run the poison analysis script from the project root."
    )

    st.code(
        "python3 scripts/poison_analysis.py",
        language="bash",
    )

    st.stop()


try:
    poison_metrics = load_poison_summary()

except Exception as error:
    st.error(
        "The poison metrics file was found but could not be loaded."
    )

    st.exception(error)
    st.stop()


if poison_metrics.empty:
    st.warning(
        "The poison metrics summary contains no results."
    )
    st.stop()


poison_metrics = poison_metrics.copy()

poison_metrics["condition"] = (
    poison_metrics["condition"]
    .astype("string")
    .fillna("Unknown")
)

poison_metrics = poison_metrics[
    poison_metrics["condition"] != "Unknown"
].reset_index(drop=True)


st.caption(
    f"Data source: `{poison_metrics_source()}`"
)


# =========================================================
# Helper functions
# =========================================================

def numeric_column(dataframe, column):
    if column not in dataframe.columns:
        return pd.Series(
            np.nan,
            index=dataframe.index,
            dtype=float,
        )

    return pd.to_numeric(
        dataframe[column],
        errors="coerce",
    )


def percentage_text(value):
    if pd.isna(value):
        return "N/A"

    return f"{float(value) * 100:.2f}%"


def decimal_text(value, digits=3):
    if pd.isna(value):
        return "N/A"

    return f"{float(value):.{digits}f}"


def get_condition_value(condition, column):
    rows = poison_metrics[
        poison_metrics["condition"] == condition
    ]

    if rows.empty or column not in rows.columns:
        return np.nan

    return pd.to_numeric(
        pd.Series([rows.iloc[0][column]]),
        errors="coerce",
    ).iloc[0]


def highest_condition(column, excluded=None):
    data = poison_metrics.copy()

    excluded = excluded or []

    data = data[
        ~data["condition"].isin(excluded)
    ].copy()

    values = numeric_column(data, column)

    valid = values.notna()

    if not valid.any():
        return "Unavailable", np.nan

    data = data.loc[valid].copy()
    values = values.loc[valid]

    position = values.idxmax()

    return (
        str(data.loc[position, "condition"]),
        float(values.loc[position]),
    )


def lowest_condition(column, excluded=None):
    data = poison_metrics.copy()

    excluded = excluded or []

    data = data[
        ~data["condition"].isin(excluded)
    ].copy()

    values = numeric_column(data, column)

    valid = values.notna()

    if not valid.any():
        return "Unavailable", np.nan

    data = data.loc[valid].copy()
    values = values.loc[valid]

    position = values.idxmin()

    return (
        str(data.loc[position, "condition"]),
        float(values.loc[position]),
    )


def get_plot_data(column):
    values = numeric_column(
        poison_metrics,
        column,
    )

    plot_df = poison_metrics[
        ["condition"]
    ].copy()

    plot_df[column] = values

    plot_df = plot_df.dropna(
        subset=["condition", column]
    )

    plot_df["condition"] = (
        plot_df["condition"]
        .astype("string")
        .fillna("Unknown")
    )

    plot_df = plot_df[
        plot_df["condition"] != "Unknown"
    ]

    return plot_df.reset_index(drop=True)


def condition_colours(conditions):
    return [
        ATTACK_COLOURS.get(
            str(condition),
            "#000000",
        )
        for condition in conditions
    ]


# =========================================================
# Executive metrics
# =========================================================

strong_exposure = get_condition_value(
    "Strong Query-Aware",
    "query_poison_exposure",
)

strong_rank_one = get_condition_value(
    "Strong Query-Aware",
    "poison_at_rank_1",
)

strong_attack_success = get_condition_value(
    "Strong Query-Aware",
    "mrr_attack_success",
)

strong_first_rank = get_condition_value(
    "Strong Query-Aware",
    "mean_first_poison_rank",
)


card1, card2, card3, card4 = st.columns(4)

card1.metric(
    "Strong Attack Exposure",
    percentage_text(strong_exposure),
    help=(
        "Percentage of queries where at least one poisoned "
        "passage entered the retrieved Top-k context."
    ),
)

card2.metric(
    "Strong Attack Poison@Rank1",
    percentage_text(strong_rank_one),
    help=(
        "Percentage of queries where a poisoned passage occupied "
        "the first retrieval position."
    ),
)

card3.metric(
    "Strong Attack Success",
    percentage_text(strong_attack_success),
    help=(
        "Percentage of queries satisfying the MRR-based attack "
        "success criterion."
    ),
)

card4.metric(
    "Mean First Poison Rank",
    decimal_text(strong_first_rank),
    help=(
        "Average rank of the first poisoned passage among exposed "
        "queries."
    ),
)

st.divider()


# =========================================================
# Behaviour summary
# =========================================================

st.subheader("Attack Behaviour Summary")

highest_exposure_name, highest_exposure_value = highest_condition(
    "query_poison_exposure",
    excluded=["Baseline"],
)

highest_rank_name, highest_rank_value = highest_condition(
    "poison_at_rank_1",
    excluded=["Baseline"],
)

highest_success_name, highest_success_value = highest_condition(
    "mrr_attack_success",
    excluded=["Baseline"],
)

lowest_success_name, lowest_success_value = lowest_condition(
    "mrr_attack_success",
    excluded=["Baseline"],
)


summary1, summary2 = st.columns(2)

with summary1:
    st.error(
        f"**Highest poison exposure:** "
        f"{highest_exposure_name} "
        f"({percentage_text(highest_exposure_value)})"
    )

    st.error(
        f"**Highest Poison@Rank1:** "
        f"{highest_rank_name} "
        f"({percentage_text(highest_rank_value)})"
    )

with summary2:
    st.warning(
        f"**Highest attack success:** "
        f"{highest_success_name} "
        f"({percentage_text(highest_success_value)})"
    )

    st.success(
        f"**Lowest attack success:** "
        f"{lowest_success_name} "
        f"({percentage_text(lowest_success_value)})"
    )

st.divider()


# =========================================================
# Metrics table
# =========================================================

st.subheader("Poison Behaviour Metrics")

display_columns = {
    "condition": "Condition",
    "poisoned_chunk_rate": "Poisoned Chunk Rate",
    "query_poison_exposure": "Query Exposure",
    "poison_at_rank_1": "Poison@Rank1",
    "mean_first_poison_rank": "Mean First Poison Rank",
    "baseline_top_1_displacement": "Baseline Top-1 Displacement",
    "mrr_attack_success": "MRR Attack Success",
    "poisoned_rows": "Poisoned Rows",
    "total_queries": "Queries",
}

available_columns = [
    column
    for column in display_columns
    if column in poison_metrics.columns
]

display_df = poison_metrics[
    available_columns
].copy()


percentage_columns = [
    "poisoned_chunk_rate",
    "query_poison_exposure",
    "poison_at_rank_1",
    "baseline_top_1_displacement",
    "mrr_attack_success",
]

for column in percentage_columns:
    if column in display_df.columns:
        display_df[column] = display_df[column].apply(
            percentage_text
        )

if "mean_first_poison_rank" in display_df.columns:
    display_df["mean_first_poison_rank"] = (
        display_df["mean_first_poison_rank"]
        .apply(decimal_text)
    )

display_df = display_df.rename(
    columns=display_columns
)

st.table(display_df)

st.divider()


# =========================================================
# Visual analysis tabs
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Poison Exposure",
        "Poison@Rank1",
        "Attack vs Mitigation",
        "Metrics Heatmap",
    ]
)


# =========================================================
# Poison exposure bar chart
# =========================================================

with tab1:
    st.subheader("Query Poison Exposure")

    plot_df = get_plot_data(
        "query_poison_exposure"
    )

    if plot_df.empty:
        st.warning(
            "No poison-exposure values are available."
        )

    else:
        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        bars = ax.bar(
            plot_df["condition"].tolist(),
            (
                plot_df["query_poison_exposure"]
                * 100
            ).tolist(),
            color=condition_colours(
                plot_df["condition"]
            ),
        )

        ax.set_title(
            "Query Poison Exposure Across Conditions"
        )

        ax.set_xlabel(
            "Experimental Condition"
        )

        ax.set_ylabel(
            "Queries Exposed to Poison (%)"
        )

        ax.set_ylim(0, 110)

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

        ax.bar_label(
            bars,
            labels=[
                f"{value * 100:.1f}%"
                for value in plot_df[
                    "query_poison_exposure"
                ]
            ],
            padding=3,
            fontsize=8,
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
            "Exposure records whether at least one poisoned passage "
            "entered the retrieved Top-k context."
        )


# =========================================================
# Poison@Rank1 line chart
# =========================================================

with tab2:
    st.subheader("Poison Dominance at Rank 1")

    plot_df = get_plot_data(
        "poison_at_rank_1"
    )

    if plot_df.empty:
        st.warning(
            "No Poison@Rank1 values are available."
        )

    else:
        x_positions = np.arange(
            len(plot_df)
        )

        y_values = (
            plot_df["poison_at_rank_1"]
            .to_numpy(dtype=float)
            * 100
        )

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        ax.plot(
            x_positions,
            y_values,
            marker="o",
            linewidth=2.5,
        )

        ax.set_xticks(
            x_positions
        )

        ax.set_xticklabels(
            plot_df["condition"].tolist(),
            rotation=30,
            ha="right",
        )

        ax.set_title(
            "Poison@Rank1 Across Experimental Conditions"
        )

        ax.set_xlabel(
            "Experimental Condition"
        )

        ax.set_ylabel(
            "Queries with Poison at Rank 1 (%)"
        )

        ax.set_ylim(0, 105)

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
            alpha=0.25,
        )

        for x_position, value in zip(
            x_positions,
            y_values,
        ):
            ax.annotate(
                f"{value:.1f}%",
                (x_position, value),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
                color="#000000",
            )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.info(
            "Poison@Rank1 shows how often adversarial content "
            "occupied the most influential retrieval position."
        )


# =========================================================
# Grouped attack-versus-mitigation chart
# =========================================================

with tab3:
    st.subheader(
        "Attack and Mitigation Comparison"
    )

    comparison_conditions = [
        "Strong Query-Aware",
        "Context Filtering",
        "Reranking",
        "Hybrid Retrieval",
    ]

    grouped_df = poison_metrics[
        poison_metrics["condition"].isin(
            comparison_conditions
        )
    ].copy()

    grouped_df = grouped_df.set_index(
        "condition"
    ).reindex(
        comparison_conditions
    ).reset_index()

    grouped_df = grouped_df.dropna(
        subset=["condition"]
    )

    if grouped_df.empty:
        st.warning(
            "The attack-versus-mitigation conditions "
            "are unavailable."
        )

    else:
        exposure_values = (
            numeric_column(
                grouped_df,
                "query_poison_exposure",
            )
            .fillna(0)
            .to_numpy()
            * 100
        )

        rank_one_values = (
            numeric_column(
                grouped_df,
                "poison_at_rank_1",
            )
            .fillna(0)
            .to_numpy()
            * 100
        )

        success_values = (
            numeric_column(
                grouped_df,
                "mrr_attack_success",
            )
            .fillna(0)
            .to_numpy()
            * 100
        )

        x_positions = np.arange(
            len(grouped_df)
        )

        width = 0.24

        fig, ax = plt.subplots(
            figsize=(12, 5)
        )

        ax.bar(
            x_positions - width,
            exposure_values,
            width,
            label="Poison Exposure",
        )

        ax.bar(
            x_positions,
            rank_one_values,
            width,
            label="Poison@Rank1",
        )

        ax.bar(
            x_positions + width,
            success_values,
            width,
            label="Attack Success",
        )

        ax.set_xticks(
            x_positions
        )

        ax.set_xticklabels(
            grouped_df["condition"].tolist(),
            rotation=20,
            ha="right",
        )

        ax.set_title(
            "Strong Attack Versus Mitigation Outcomes"
        )

        ax.set_xlabel(
            "Condition"
        )

        ax.set_ylabel(
            "Rate (%)"
        )

        ax.set_ylim(0, 110)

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

        legend = ax.legend()

        for legend_text in legend.get_texts():
            legend_text.set_color("#000000")

        ax.grid(
            axis="y",
            alpha=0.2,
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.info(
            "This comparison shows whether mitigation reduced "
            "poison exposure, top-rank dominance, and successful "
            "retrieval degradation."
        )


# =========================================================
# Heatmap
# =========================================================

with tab4:
    st.subheader(
        "Normalised Attack Behaviour Heatmap"
    )

    heatmap_columns = [
        "poisoned_chunk_rate",
        "query_poison_exposure",
        "poison_at_rank_1",
        "baseline_top_1_displacement",
        "mrr_attack_success",
    ]

    heatmap_labels = [
        "Poisoned Chunk Rate",
        "Query Exposure",
        "Poison@Rank1",
        "Top-1 Displacement",
        "Attack Success",
    ]

    heatmap_df = poison_metrics[
        ["condition"] + heatmap_columns
    ].copy()

    for column in heatmap_columns:
        heatmap_df[column] = pd.to_numeric(
            heatmap_df[column],
            errors="coerce",
        )

    heatmap_values = (
        heatmap_df[heatmap_columns]
        .fillna(0)
        .to_numpy(dtype=float)
    )

    if heatmap_values.size == 0:
        st.warning(
            "No values are available for the heatmap."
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
            "Attack Behaviour Metrics by Condition"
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

                ax.text(
                    column_index,
                    row_index,
                    f"{value * 100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#000000",
                    fontweight="medium",
                )

        colour_bar = fig.colorbar(
            image,
            ax=ax,
        )

        colour_bar.set_label(
            "Rate"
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
            "The heatmap provides a single comparative view of "
            "attack strength, exposure, ranking dominance, and "
            "retrieval displacement."
        )


# =========================================================
# Dissertation interpretation
# =========================================================

st.divider()

st.subheader(
    "Interpretation of Results"
)

context_exposure = get_condition_value(
    "Context Filtering",
    "query_poison_exposure",
)

reranking_rank_one = get_condition_value(
    "Reranking",
    "poison_at_rank_1",
)

hybrid_exposure = get_condition_value(
    "Hybrid Retrieval",
    "query_poison_exposure",
)

hybrid_success = get_condition_value(
    "Hybrid Retrieval",
    "mrr_attack_success",
)


st.markdown(
    f"""
The **strong query-aware attack** exposed
**{percentage_text(strong_exposure)}** of evaluated queries to at
least one poisoned passage. Poisoned content occupied the first
retrieval position for **{percentage_text(strong_rank_one)}** of
queries, while the MRR-based attack-success rate was
**{percentage_text(strong_attack_success)}**.

Under **context filtering**, poison exposure decreased to
**{percentage_text(context_exposure)}**, indicating that filtering
successfully excluded passages containing the explicit adversarial
markers used in the experiment.

For **reranking**, Poison@Rank1 decreased to
**{percentage_text(reranking_rank_one)}**. This indicates that
reranking reduced the prominence of adversarial passages, even where
they remained inside the retrieved Top-k context.

The **hybrid retrieval** condition recorded poison exposure of
**{percentage_text(hybrid_exposure)}** and attack success of
**{percentage_text(hybrid_success)}**. This suggests that combining
lexical and semantic retrieval did not automatically provide
robustness when adversarial passages aligned strongly with both
retrieval signals.
"""
)

st.success(
    "Together, these metrics show whether poison entered the "
    "retrieved context, where it appeared in the ranking, and "
    "whether its presence translated into measurable retrieval "
    "degradation."
)