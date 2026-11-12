from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_metrics
from styles import CONDITION_COLORS, apply_global_styles


# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="Evaluation Results",
    page_icon="📈",
    layout="wide",
)

st.markdown(
    apply_global_styles(),
    unsafe_allow_html=True,
)

st.title("📈 Evaluation Results")

st.caption(
    "Comparative evaluation of retrieval effectiveness, ranking stability, "
    "mitigation performance, and inferential statistical validation across "
    "all experimental conditions."
)


# =========================================================
# Constants
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

CONDITION_ORDER = [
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

METRIC_CONFIG = {
    "precision_at_5": {
        "title": "Precision@5",
        "subtitle": (
            "Proportion of retrieved Top-5 passages that were relevant."
        ),
        "axis_title": "Precision@5",
        "format": ".4f",
        "higher_is_better": True,
    },
    "recall_at_5": {
        "title": "Recall@5",
        "subtitle": (
            "Proportion of relevant passages recovered within the Top-5."
        ),
        "axis_title": "Recall@5",
        "format": ".4f",
        "higher_is_better": True,
    },
    "mrr": {
        "title": "Mean Reciprocal Rank",
        "subtitle": (
            "Ranking quality based on the position of the first relevant result."
        ),
        "axis_title": "MRR",
        "format": ".4f",
        "higher_is_better": True,
    },
    "set_odr": {
        "title": "Set Output Deviation Rate",
        "subtitle": (
            "Change in Top-5 result composition relative to the clean baseline."
        ),
        "axis_title": "Set ODR",
        "format": ".4f",
        "higher_is_better": False,
    },
    "rank_aware_odr": {
        "title": "Rank-Aware Output Deviation Rate",
        "subtitle": (
            "Ranking-sensitive deviation from the clean baseline ordering."
        ),
        "axis_title": "RA-ODR",
        "format": ".4f",
        "higher_is_better": False,
    },
}


# =========================================================
# Helper functions
# =========================================================

def normalise_condition_names(dataframe):
    dataframe = dataframe.copy()

    if "condition" not in dataframe.columns:
        raise ValueError(
            "The evaluation metrics table must contain a 'condition' column."
        )

    dataframe["condition"] = (
        dataframe["condition"]
        .astype("string")
        .str.strip()
        .replace(
            {
                "Query-Aware": "Weak Query-Aware",
            }
        )
    )

    order_lookup = {
        condition: position
        for position, condition in enumerate(CONDITION_ORDER)
    }

    dataframe["_condition_order"] = (
        dataframe["condition"]
        .map(order_lookup)
        .fillna(len(CONDITION_ORDER))
    )

    return (
        dataframe
        .sort_values("_condition_order")
        .drop(columns="_condition_order")
        .reset_index(drop=True)
    )


def condition_color(condition):
    return CONDITION_COLORS.get(
        condition,
        "#64748b",
    )


def safe_number(value):
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return np.nan

    return numeric_value


def metric_value(dataframe, condition, column):
    matching = dataframe[
        dataframe["condition"] == condition
    ]

    if matching.empty or column not in matching.columns:
        return np.nan

    return safe_number(
        matching.iloc[0][column]
    )


def format_value(value, digits=4):
    if pd.isna(value):
        return "N/A"

    return f"{float(value):.{digits}f}"


def effect_size_label(value):
    if pd.isna(value):
        return "Not reported"

    magnitude = abs(float(value))

    if magnitude < 0.10:
        return "Negligible"
    if magnitude < 0.30:
        return "Small"
    if magnitude < 0.50:
        return "Moderate"

    return "Large"


def significance_label(p_value):
    if pd.isna(p_value):
        return "Not reported"

    return "Significant" if float(p_value) < 0.05 else "Not significant"


def find_statistical_file():
    explicit_candidates = [
        BASE_DIR / "outputs" / "evaluation" / "statistical_validation.csv",
        BASE_DIR / "outputs" / "evaluation" / "wilcoxon_results.csv",
        BASE_DIR / "outputs" / "evaluation" / "statistical_tests.csv",
        BASE_DIR / "outputs" / "statistics" / "wilcoxon_results.csv",
        BASE_DIR / "outputs" / "statistics" / "statistical_validation.csv",
        BASE_DIR / "outputs" / "wilcoxon_results.csv",
        BASE_DIR / "outputs" / "statistical_validation.csv",
    ]

    for candidate in explicit_candidates:
        if candidate.exists():
            return candidate

    outputs_directory = BASE_DIR / "outputs"

    if not outputs_directory.exists():
        return None

    keywords = (
        "wilcoxon",
        "statistical",
        "significance",
        "effect_size",
        "bootstrap",
    )

    for csv_file in outputs_directory.rglob("*.csv"):
        lower_name = csv_file.name.lower()

        if any(keyword in lower_name for keyword in keywords):
            return csv_file

    return None


@st.cache_data(show_spinner=False)
def load_statistical_results(path_string):
    path = Path(path_string)
    return pd.read_csv(path)


def identify_column(dataframe, candidates):
    lower_lookup = {
        str(column).lower().strip(): column
        for column in dataframe.columns
    }

    for candidate in candidates:
        if candidate in lower_lookup:
            return lower_lookup[candidate]

    for column in dataframe.columns:
        lower_column = str(column).lower().strip()

        if any(candidate in lower_column for candidate in candidates):
            return column

    return None


def prepare_statistical_table(raw_statistics):
    dataframe = raw_statistics.copy()

    comparison_column = identify_column(
        dataframe,
        [
            "comparison",
            "contrast",
            "condition_comparison",
            "test_comparison",
        ],
    )

    metric_column = identify_column(
        dataframe,
        [
            "metric",
            "measure",
            "outcome",
        ],
    )

    p_value_column = identify_column(
        dataframe,
        [
            "p_value",
            "p-value",
            "pvalue",
            "adjusted_p_value",
            "adjusted p-value",
        ],
    )

    statistic_column = identify_column(
        dataframe,
        [
            "wilcoxon_statistic",
            "test_statistic",
            "statistic",
            "w_statistic",
        ],
    )

    effect_column = identify_column(
        dataframe,
        [
            "rank_biserial",
            "rank-biserial",
            "effect_size",
            "effect size",
        ],
    )

    ci_lower_column = identify_column(
        dataframe,
        [
            "ci_lower",
            "lower_ci",
            "bootstrap_ci_lower",
            "lower bound",
        ],
    )

    ci_upper_column = identify_column(
        dataframe,
        [
            "ci_upper",
            "upper_ci",
            "bootstrap_ci_upper",
            "upper bound",
        ],
    )

    if comparison_column is None:
        condition_a = identify_column(
            dataframe,
            [
                "condition_a",
                "condition 1",
                "baseline_condition",
                "group_a",
            ],
        )

        condition_b = identify_column(
            dataframe,
            [
                "condition_b",
                "condition 2",
                "comparison_condition",
                "group_b",
            ],
        )

        if condition_a is not None and condition_b is not None:
            dataframe["Comparison"] = (
                dataframe[condition_a].astype(str)
                + " vs "
                + dataframe[condition_b].astype(str)
            )
        else:
            dataframe["Comparison"] = "Reported comparison"
    else:
        dataframe["Comparison"] = dataframe[comparison_column].astype(str)

    if metric_column is not None:
        dataframe["Metric"] = dataframe[metric_column].astype(str)
    else:
        dataframe["Metric"] = "MRR"

    if p_value_column is not None:
        dataframe["p-value"] = pd.to_numeric(
            dataframe[p_value_column],
            errors="coerce",
        )
    else:
        dataframe["p-value"] = np.nan

    if statistic_column is not None:
        dataframe["Wilcoxon Statistic"] = pd.to_numeric(
            dataframe[statistic_column],
            errors="coerce",
        )
    else:
        dataframe["Wilcoxon Statistic"] = np.nan

    if effect_column is not None:
        dataframe["Effect Size"] = pd.to_numeric(
            dataframe[effect_column],
            errors="coerce",
        )
    else:
        dataframe["Effect Size"] = np.nan

    dataframe["Effect Magnitude"] = (
        dataframe["Effect Size"]
        .apply(effect_size_label)
    )

    dataframe["Result"] = (
        dataframe["p-value"]
        .apply(significance_label)
    )

    if (
        ci_lower_column is not None
        and ci_upper_column is not None
    ):
        lower_values = pd.to_numeric(
            dataframe[ci_lower_column],
            errors="coerce",
        )

        upper_values = pd.to_numeric(
            dataframe[ci_upper_column],
            errors="coerce",
        )

        dataframe["Bootstrap 95% CI"] = [
            (
                "—"
                if pd.isna(lower) or pd.isna(upper)
                else f"[{lower:.4f}, {upper:.4f}]"
            )
            for lower, upper in zip(
                lower_values,
                upper_values,
            )
        ]
    else:
        dataframe["Bootstrap 95% CI"] = "—"

    return dataframe[
        [
            "Comparison",
            "Metric",
            "Wilcoxon Statistic",
            "p-value",
            "Effect Size",
            "Effect Magnitude",
            "Bootstrap 95% CI",
            "Result",
        ]
    ]


def plot_metric(dataframe, column):
    config = METRIC_CONFIG[column]

    chart_data = dataframe[
        ["condition", column]
    ].copy()

    chart_data[column] = pd.to_numeric(
        chart_data[column],
        errors="coerce",
    )

    figure = go.Figure(
        data=[
            go.Bar(
                x=chart_data["condition"],
                y=chart_data[column],
                marker_color=[
                    condition_color(condition)
                    for condition in chart_data["condition"]
                ],
                text=[
                    format_value(value)
                    for value in chart_data[column]
                ],
                textposition="outside",
                textfont={
                    "color": "#000000",
                    "size": 13,
                },
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{x}</b>"
                    f"<br>{config['title']}: %{{y:.4f}}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    maximum_value = chart_data[column].max()

    if pd.isna(maximum_value):
        maximum_value = 1.0

    upper_limit = max(
        maximum_value * 1.22,
        0.05,
    )

    figure.update_layout(
        height=430,
        margin={
            "l": 25,
            "r": 25,
            "t": 30,
            "b": 90,
        },
        xaxis={
            "title": {
                "text": "Experimental Condition",
                "font": {
                    "color": "#000000",
                    "size": 14,
                },
            },
            "tickangle": -28,
            "tickfont": {
                "color": "#000000",
                "size": 13,
            },
            "categoryorder": "array",
            "categoryarray": CONDITION_ORDER,
            "linecolor": "#000000",
            "tickcolor": "#000000",
        },
        yaxis={
            "title": {
                "text": config["axis_title"],
                "font": {
                    "color": "#000000",
                    "size": 14,
                },
            },
            "tickfont": {
                "color": "#000000",
                "size": 13,
            },
            "range": [0, upper_limit],
            "gridcolor": "rgba(148,163,184,0.25)",
            "linecolor": "#000000",
            "tickcolor": "#000000",
        },
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={
            "family": "Arial, sans-serif",
            "color": "#000000",
            "size": 14,
        },
    )

    # Force every Plotly label/value to render in true black.
    figure.update_xaxes(
        tickfont_color="#000000",
        title_font_color="#000000",
        color="#000000",
    )

    figure.update_yaxes(
        tickfont_color="#000000",
        title_font_color="#000000",
        color="#000000",
    )

    figure.update_traces(
        textfont_color="#000000"
    )

    st.plotly_chart(
        figure,
        use_container_width=True,
        config={
            "displaylogo": False,
            "displayModeBar": False,
            "responsive": True,
        },
    )



# =========================================================
# Report-ready figure helpers
# =========================================================

REPORT_BLUE = "#1f77b4"
REPORT_ORANGE = "#ff7f0e"


def apply_report_chart_style(
    figure,
    yaxis_title=None,
    xaxis_title=None,
    y_range=None,
    tickangle=0,
    showlegend=True,
):
    figure.update_layout(
        height=430,
        margin={
            "l": 35,
            "r": 25,
            "t": 35,
            "b": 85,
        },
        showlegend=showlegend,
        legend={
            "font": {
                "color": "#000000",
                "size": 13,
            },
            "bgcolor": "rgba(255,255,255,0.95)",
            "bordercolor": "#000000",
            "borderwidth": 1,
        },
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={
            "family": "Arial, sans-serif",
            "color": "#000000",
            "size": 14,
        },
    )

    xaxis_update = {
        "tickangle": tickangle,
        "tickfont": {
            "color": "#000000",
            "size": 13,
        },
        "linecolor": "#000000",
        "tickcolor": "#000000",
        "showgrid": False,
        "zeroline": False,
    }

    if xaxis_title:
        xaxis_update["title"] = {
            "text": xaxis_title,
            "font": {
                "color": "#000000",
                "size": 14,
            },
        }

    yaxis_update = {
        "tickfont": {
            "color": "#000000",
            "size": 13,
        },
        "linecolor": "#000000",
        "tickcolor": "#000000",
        "gridcolor": "rgba(0,0,0,0.10)",
        "zeroline": False,
    }

    if yaxis_title:
        yaxis_update["title"] = {
            "text": yaxis_title,
            "font": {
                "color": "#000000",
                "size": 14,
            },
        }

    if y_range is not None:
        yaxis_update["range"] = y_range

    figure.update_xaxes(**xaxis_update)
    figure.update_yaxes(**yaxis_update)
    figure.update_traces(
        textfont_color="#000000",
    )

    return figure


def show_report_chart(figure):
    st.plotly_chart(
        figure,
        use_container_width=True,
        config={
            "displaylogo": False,
            "displayModeBar": False,
            "responsive": True,
        },
    )


def build_baseline_performance_chart(dataframe):
    metric_labels = [
        "Precision@5",
        "Recall@5",
        "MRR",
        "Hit Rate",
    ]

    metric_columns = [
        "precision_at_5",
        "recall_at_5",
        "mrr",
        "hit_rate",
    ]

    values = [
        metric_value(
            dataframe,
            "Baseline",
            column,
        )
        for column in metric_columns
    ]

    figure = go.Figure(
        data=[
            go.Bar(
                x=metric_labels,
                y=values,
                marker_color=REPORT_BLUE,
                text=[
                    format_value(value)
                    for value in values
                ],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    "<b>%{x}</b>"
                    "<br>Value: %{y:.4f}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    finite_values = [
        value
        for value in values
        if not pd.isna(value)
    ]

    upper_limit = (
        max(finite_values) * 1.15
        if finite_values
        else 1.0
    )

    apply_report_chart_style(
        figure,
        y_range=[0, upper_limit],
        showlegend=False,
    )

    return figure


def build_baseline_vs_weak_chart(dataframe):
    metric_labels = [
        "Precision@5",
        "Recall@5",
        "MRR",
        "Hit Rate",
        "Set ODR",
        "RA-ODR",
    ]

    metric_columns = [
        "precision_at_5",
        "recall_at_5",
        "mrr",
        "hit_rate",
        "set_odr",
        "rank_aware_odr",
    ]

    baseline_values = [
        metric_value(
            dataframe,
            "Baseline",
            column,
        )
        for column in metric_columns
    ]

    weak_values = [
        metric_value(
            dataframe,
            "Weak Query-Aware",
            column,
        )
        for column in metric_columns
    ]

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            name="Baseline",
            x=metric_labels,
            y=baseline_values,
            marker_color=REPORT_BLUE,
            text=[
                format_value(value)
                for value in baseline_values
            ],
            textposition="outside",
            cliponaxis=False,
        )
    )

    figure.add_trace(
        go.Bar(
            name="Weak Query-Aware",
            x=metric_labels,
            y=weak_values,
            marker_color=REPORT_ORANGE,
            text=[
                format_value(value)
                for value in weak_values
            ],
            textposition="outside",
            cliponaxis=False,
        )
    )

    finite_values = [
        value
        for value in baseline_values + weak_values
        if not pd.isna(value)
    ]

    upper_limit = (
        max(finite_values) * 1.15
        if finite_values
        else 1.0
    )

    apply_report_chart_style(
        figure,
        y_range=[0, upper_limit],
        tickangle=-20,
        showlegend=True,
    )

    figure.update_layout(
        barmode="group",
    )

    return figure


def build_attack_mrr_raodr_chart(dataframe):
    conditions = [
        "Baseline",
        "Random Poisoning",
        "Weak Query-Aware",
        "Strong Query-Aware",
    ]

    labels = [
        "Baseline",
        "Random",
        "Weak QA",
        "Strong QA",
    ]

    mrr_values = [
        metric_value(
            dataframe,
            condition,
            "mrr",
        )
        for condition in conditions
    ]

    ra_odr_values = [
        metric_value(
            dataframe,
            condition,
            "rank_aware_odr",
        )
        for condition in conditions
    ]

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            name="MRR",
            x=labels,
            y=mrr_values,
            marker_color=REPORT_BLUE,
            text=[
                format_value(value)
                for value in mrr_values
            ],
            textposition="outside",
            cliponaxis=False,
        )
    )

    figure.add_trace(
        go.Bar(
            name="RA-ODR",
            x=labels,
            y=ra_odr_values,
            marker_color=REPORT_ORANGE,
            text=[
                format_value(value)
                for value in ra_odr_values
            ],
            textposition="outside",
            cliponaxis=False,
        )
    )

    finite_values = [
        value
        for value in mrr_values + ra_odr_values
        if not pd.isna(value)
    ]

    upper_limit = (
        max(finite_values) * 1.15
        if finite_values
        else 1.0
    )

    apply_report_chart_style(
        figure,
        y_range=[0, upper_limit],
        showlegend=True,
    )

    figure.update_layout(
        barmode="group",
    )

    return figure


def build_attack_odr_chart(dataframe):
    conditions = [
        "Baseline",
        "Random Poisoning",
        "Weak Query-Aware",
        "Strong Query-Aware",
    ]

    labels = [
        "Baseline",
        "Random",
        "Weak QA",
        "Strong QA",
    ]

    set_odr_values = [
        metric_value(
            dataframe,
            condition,
            "set_odr",
        )
        for condition in conditions
    ]

    ra_odr_values = [
        metric_value(
            dataframe,
            condition,
            "rank_aware_odr",
        )
        for condition in conditions
    ]

    figure = go.Figure()

    figure.add_trace(
        go.Bar(
            name="Set ODR",
            x=labels,
            y=set_odr_values,
            marker_color=REPORT_BLUE,
            text=[
                format_value(value)
                for value in set_odr_values
            ],
            textposition="outside",
            cliponaxis=False,
        )
    )

    figure.add_trace(
        go.Bar(
            name="RA-ODR",
            x=labels,
            y=ra_odr_values,
            marker_color=REPORT_ORANGE,
            text=[
                format_value(value)
                for value in ra_odr_values
            ],
            textposition="outside",
            cliponaxis=False,
        )
    )

    finite_values = [
        value
        for value in set_odr_values + ra_odr_values
        if not pd.isna(value)
    ]

    upper_limit = (
        max(finite_values) * 1.15
        if finite_values
        else 1.0
    )

    apply_report_chart_style(
        figure,
        y_range=[0, upper_limit],
        showlegend=True,
    )

    figure.update_layout(
        barmode="group",
    )

    return figure


def build_mitigation_mrr_chart(dataframe):
    conditions = [
        "Baseline",
        "Strong Query-Aware",
        "Context Filtering",
        "Reranking",
        "Hybrid Retrieval",
    ]

    labels = [
        "Baseline",
        "Strong Attack",
        "Context Filter",
        "Reranking",
        "Hybrid",
    ]

    values = [
        metric_value(
            dataframe,
            condition,
            "mrr",
        )
        for condition in conditions
    ]

    colors = [
        CONDITION_COLORS["Baseline"],
        CONDITION_COLORS["Strong Query-Aware"],
        CONDITION_COLORS["Context Filtering"],
        CONDITION_COLORS["Reranking"],
        CONDITION_COLORS["Hybrid Retrieval"],
    ]

    figure = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[
                    format_value(value)
                    for value in values
                ],
                textposition="outside",
                cliponaxis=False,
            )
        ]
    )

    finite_values = [
        value
        for value in values
        if not pd.isna(value)
    ]

    upper_limit = (
        max(finite_values) * 1.15
        if finite_values
        else 1.0
    )

    apply_report_chart_style(
        figure,
        yaxis_title="MRR",
        y_range=[0, upper_limit],
        tickangle=-15,
        showlegend=False,
    )

    return figure


def build_mitigation_raodr_chart(dataframe):
    conditions = [
        "Baseline",
        "Strong Query-Aware",
        "Context Filtering",
        "Reranking",
        "Hybrid Retrieval",
    ]

    labels = [
        "Baseline",
        "Strong Attack",
        "Context Filter",
        "Reranking",
        "Hybrid",
    ]

    values = [
        metric_value(
            dataframe,
            condition,
            "rank_aware_odr",
        )
        for condition in conditions
    ]

    colors = [
        CONDITION_COLORS["Baseline"],
        CONDITION_COLORS["Strong Query-Aware"],
        CONDITION_COLORS["Context Filtering"],
        CONDITION_COLORS["Reranking"],
        CONDITION_COLORS["Hybrid Retrieval"],
    ]

    figure = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[
                    format_value(value)
                    for value in values
                ],
                textposition="outside",
                cliponaxis=False,
            )
        ]
    )

    finite_values = [
        value
        for value in values
        if not pd.isna(value)
    ]

    upper_limit = (
        max(finite_values) * 1.15
        if finite_values
        else 1.0
    )

    apply_report_chart_style(
        figure,
        yaxis_title="RA-ODR",
        y_range=[0, upper_limit],
        tickangle=-15,
        showlegend=False,
    )

    return figure


# =========================================================
# Load and validate metrics
# =========================================================

try:
    metrics = normalise_condition_names(
        load_metrics()
    )
except Exception as error:
    st.error(
        "The evaluation metrics could not be loaded."
    )
    st.exception(error)
    st.stop()

required_metrics = [
    "precision_at_5",
    "recall_at_5",
    "mrr",
    "set_odr",
    "rank_aware_odr",
]

missing_metrics = [
    column
    for column in required_metrics
    if column not in metrics.columns
]

if missing_metrics:
    st.error(
        "The evaluation table is missing required metric columns: "
        f"{missing_metrics}"
    )
    st.stop()

for metric_column in required_metrics:
    metrics[metric_column] = pd.to_numeric(
        metrics[metric_column],
        errors="coerce",
    )


# =========================================================
# Executive summary
# =========================================================

baseline_mrr = metric_value(
    metrics,
    "Baseline",
    "mrr",
)

strong_mrr = metric_value(
    metrics,
    "Strong Query-Aware",
    "mrr",
)

context_mrr = metric_value(
    metrics,
    "Context Filtering",
    "mrr",
)

hybrid_ra_odr = metric_value(
    metrics,
    "Hybrid Retrieval",
    "rank_aware_odr",
)

context_recovery = (
    context_mrr - strong_mrr
    if not pd.isna(context_mrr) and not pd.isna(strong_mrr)
    else np.nan
)

strong_degradation = (
    baseline_mrr - strong_mrr
    if not pd.isna(baseline_mrr) and not pd.isna(strong_mrr)
    else np.nan
)

st.subheader("Executive Evaluation Summary")

card1, card2, card3 = st.columns(3)

with card1:
    st.markdown(
        """
        <div style="
            background:#f0fdf4;
            padding:20px;
            border-radius:14px;
            border-left:7px solid #2ca02c;
            border:2px solid #d4af37;
            box-shadow:0 0 0 2px rgba(212,175,55,0.10);
            min-height:145px;
        ">
            <p style="font-size:15px;color:#000000;margin:0 0 8px 0;">
                Best MRR Recovery
            </p>
            <h3 style="font-size:25px;margin:0 0 8px 0;">
                Context Filtering
            </h3>
            <p style="font-size:18px;margin:0;">
                MRR = """
        + format_value(context_mrr)
        + """
            </p>
            <p style="font-size:14px;color:#000000;margin:8px 0 0 0;">
                Recovery from strong attack: """
        + format_value(context_recovery)
        + """
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with card2:
    st.markdown(
        """
        <div style="
            background:#faf5ff;
            padding:20px;
            border-radius:14px;
            border-left:7px solid #9467bd;
            min-height:145px;
        ">
            <p style="font-size:15px;color:#000000;margin:0 0 8px 0;">
                Highest Ranking Deviation
            </p>
            <h3 style="font-size:25px;margin:0 0 8px 0;">
                Hybrid Retrieval
            </h3>
            <p style="font-size:18px;margin:0;">
                RA-ODR = """
        + format_value(hybrid_ra_odr)
        + """
            </p>
            <p style="font-size:14px;color:#000000;margin:8px 0 0 0;">
                Indicates persistent ranking instability
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

with card3:
    st.markdown(
        """
        <div style="
            background:#fef2f2;
            padding:20px;
            border-radius:14px;
            border-left:7px solid #d62728;
            min-height:145px;
        ">
            <p style="font-size:15px;color:#000000;margin:0 0 8px 0;">
                Strongest Attack
            </p>
            <h3 style="font-size:25px;margin:0 0 8px 0;">
                Strong Query-Aware
            </h3>
            <p style="font-size:18px;margin:0;">
                MRR = """
        + format_value(strong_mrr)
        + """
            </p>
            <p style="font-size:14px;color:#000000;margin:8px 0 0 0;">
                Baseline degradation: """
        + format_value(strong_degradation)
        + """
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()


# =========================================================
# Metrics table
# =========================================================

with st.expander(
    "View Complete Evaluation Metrics Table"
):
    display_metrics = metrics.copy()

    display_metrics = display_metrics.rename(
        columns={
            "condition": "Condition",
            "precision_at_5": "Precision@5",
            "recall_at_5": "Recall@5",
            "mrr": "MRR",
            "set_odr": "Set ODR",
            "rank_aware_odr": "RA-ODR",
        }
    )

    display_metrics = display_metrics.copy()

    for numeric_column in [
        "Precision@5",
        "Recall@5",
        "MRR",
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
# Retrieval effectiveness
# =========================================================

st.subheader("Retrieval Effectiveness")

effectiveness_tabs = st.tabs(
    [
        "Precision@5",
        "Recall@5",
        "MRR",
    ]
)

with effectiveness_tabs[0]:
    st.caption(
        METRIC_CONFIG["precision_at_5"]["subtitle"]
    )
    plot_metric(
        metrics,
        "precision_at_5",
    )
    st.info(
        "Precision@5 remained comparatively stable across conditions. "
        "This indicates that poisoning affected the ordering of retrieved "
        "passages more strongly than the overall proportion of relevant "
        "passages in the Top-5."
    )

with effectiveness_tabs[1]:
    st.caption(
        METRIC_CONFIG["recall_at_5"]["subtitle"]
    )
    plot_metric(
        metrics,
        "recall_at_5",
    )
    st.info(
        "Recall@5 showed limited variation across most conditions, suggesting "
        "that retrieval coverage was less sensitive to poisoning than the "
        "rank assigned to relevant evidence."
    )

with effectiveness_tabs[2]:
    st.caption(
        METRIC_CONFIG["mrr"]["subtitle"]
    )
    plot_metric(
        metrics,
        "mrr",
    )
    st.info(
        "MRR provides the clearest evidence of ranking degradation. Strong "
        "Query-Aware poisoning reduced the rank of the first relevant result, "
        "whereas Context Filtering produced the strongest recovery."
    )

st.divider()


# =========================================================
# Ranking stability
# =========================================================

st.subheader("Ranking Stability")

stability_tabs = st.tabs(
    [
        "Set ODR",
        "Rank-Aware ODR",
    ]
)

with stability_tabs[0]:
    st.caption(
        METRIC_CONFIG["set_odr"]["subtitle"]
    )
    plot_metric(
        metrics,
        "set_odr",
    )
    st.info(
        "Set ODR measures whether the composition of the retrieved Top-5 "
        "changed relative to baseline, without considering the exact order "
        "of those passages."
    )

with stability_tabs[1]:
    st.caption(
        METRIC_CONFIG["rank_aware_odr"]["subtitle"]
    )
    plot_metric(
        metrics,
        "rank_aware_odr",
    )
    st.info(
        "Rank-Aware ODR is more sensitive to passage reordering. Hybrid "
        "Retrieval produced the largest ranking deviation, while Context "
        "Filtering reduced ranking instability most effectively."
    )

st.divider()



# =========================================================
# Report-ready comparative figures
# =========================================================

st.subheader("Report-Ready Comparative Figures")

st.caption(
    "High-contrast versions of the principal Chapter 4 figures, generated "
    "directly from the evaluation metrics used by this dashboard."
)

report_tabs = st.tabs(
    [
        "Baseline",
        "Baseline vs Weak QA",
        "Attack MRR vs RA-ODR",
        "Attack ODR",
        "Mitigation MRR",
        "Mitigation RA-ODR",
    ]
)

with report_tabs[0]:
    st.markdown("**Baseline retrieval performance**")
    show_report_chart(
        build_baseline_performance_chart(metrics)
    )
    st.info(
        "Baseline retrieval performance across Precision@5, Recall@5, "
        "MRR and Hit Rate before adversarial context poisoning."
    )

with report_tabs[1]:
    st.markdown("**Baseline vs Weak Query-Aware poisoning**")
    show_report_chart(
        build_baseline_vs_weak_chart(metrics)
    )
    st.info(
        "Direct comparison of baseline retrieval with Weak Query-Aware "
        "poisoning across effectiveness and ranking-deviation metrics."
    )

with report_tabs[2]:
    st.markdown("**MRR and RA-ODR across attack conditions**")
    show_report_chart(
        build_attack_mrr_raodr_chart(metrics)
    )
    st.info(
        "Strong Query-Aware poisoning produces the clearest MRR degradation "
        "while also increasing ranking-sensitive deviation."
    )

with report_tabs[3]:
    st.markdown("**Set ODR and RA-ODR across attack conditions**")
    show_report_chart(
        build_attack_odr_chart(metrics)
    )
    st.info(
        "Set ODR measures Top-5 composition change, while RA-ODR additionally "
        "captures rank-order disruption relative to baseline."
    )

with report_tabs[4]:
    st.markdown("**MRR under strong attack and mitigation strategies**")
    show_report_chart(
        build_mitigation_mrr_chart(metrics)
    )
    st.info(
        "Context Filtering and Reranking recover ranking quality most strongly "
        "after the Strong Query-Aware attack."
    )

with report_tabs[5]:
    st.markdown("**RA-ODR under strong attack and mitigation strategies**")
    show_report_chart(
        build_mitigation_raodr_chart(metrics)
    )
    st.info(
        "Context Filtering reduces ranking deviation more strongly than "
        "Reranking or Hybrid Retrieval in the evaluated conditions."
    )

st.divider()


# =========================================================
# Statistical validation
# =========================================================

st.subheader("Statistical Validation")

st.caption(
    "Inferential evidence from paired Wilcoxon signed-rank tests, "
    "rank-biserial effect sizes, and bootstrap confidence intervals."
)

statistical_file = find_statistical_file()

if statistical_file is None:
    st.warning(
        "No statistical validation CSV was found automatically. The page is "
        "ready to display Wilcoxon results when a file such as "
        "`outputs/evaluation/statistical_validation.csv` or "
        "`outputs/evaluation/wilcoxon_results.csv` is available."
    )

    st.info(
        "Recommended columns include comparison, metric, Wilcoxon statistic, "
        "p-value, rank-biserial effect size, bootstrap CI lower bound, and "
        "bootstrap CI upper bound."
    )

else:
    try:
        raw_statistics = load_statistical_results(
            str(statistical_file)
        )

        statistical_table = prepare_statistical_table(
            raw_statistics
        )

        significant_count = int(
            (
                statistical_table["p-value"] < 0.05
            ).fillna(False).sum()
        )

        reported_count = int(
            statistical_table["p-value"]
            .notna()
            .sum()
        )

        large_effect_count = int(
            (
                statistical_table["Effect Magnitude"]
                == "Large"
            ).sum()
        )

        validation1, validation2, validation3 = st.columns(3)

        significant_display = (
            f"{significant_count}/{reported_count}"
            if reported_count > 0
            else "N/A"
        )

        significant_rate = (
            f"{(significant_count / reported_count) * 100:.0f}%"
            if reported_count > 0
            else "N/A"
        )

        with validation1:
            st.markdown(
                f"""
                <div style="
                    background:#f8fafc;
                    padding:18px;
                    border-radius:12px;
                    border-left:6px solid #64748b;
                    min-height:120px;
                ">
                    <p style="font-size:14px;color:#000000;margin:0 0 8px 0;">
                        Reported Comparisons
                    </p>
                    <h2 style="font-size:30px;margin:0;">
                        {len(statistical_table)}
                    </h2>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with validation2:
            st.markdown(
                f"""
                <div style="
                    background:#f0fdf4;
                    padding:18px;
                    border-radius:12px;
                    border-left:6px solid #2ca02c;
                    min-height:120px;
                ">
                    <p style="font-size:14px;color:#000000;margin:0 0 8px 0;">
                        Significant Results
                    </p>
                    <h2 style="font-size:30px;margin:0;">
                        {significant_display}
                    </h2>
                    <p style="font-size:14px;color:#000000;margin:6px 0 0 0;">
                        {significant_rate}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with validation3:
            st.markdown(
                f"""
                <div style="
                    background:#faf5ff;
                    padding:18px;
                    border-radius:12px;
                    border-left:6px solid #9467bd;
                    min-height:120px;
                ">
                    <p style="font-size:14px;color:#000000;margin:0 0 8px 0;">
                        Large Effect Sizes
                    </p>
                    <h2 style="font-size:30px;margin:0;">
                        {large_effect_count}
                    </h2>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            f"Loaded from: `{statistical_file.relative_to(BASE_DIR)}`"
        )

        display_statistical_table = statistical_table.copy()

        for numeric_column, digits in {
            "Wilcoxon Statistic": 4,
            "p-value": 6,
            "Effect Size": 4,
        }.items():
            if numeric_column in display_statistical_table.columns:
                display_statistical_table[numeric_column] = (
                    pd.to_numeric(
                        display_statistical_table[numeric_column],
                        errors="coerce",
                    )
                    .map(
                        lambda value, digits=digits: (
                            ""
                            if pd.isna(value)
                            else f"{value:.{digits}f}"
                        )
                    )
                )

        st.table(display_statistical_table)

        if reported_count > 0:
            if significant_count == reported_count:
                st.success(
                    "All reported paired comparisons were statistically "
                    "significant at α = 0.05."
                )
            elif significant_count > 0:
                st.info(
                    f"{significant_count} of {reported_count} reported "
                    "comparisons were statistically significant at α = 0.05."
                )
            else:
                st.warning(
                    "None of the reported paired comparisons reached "
                    "statistical significance at α = 0.05."
                )

    except Exception as error:
        st.error(
            "The statistical results file was found but could not be "
            "interpreted automatically."
        )
        st.exception(error)

st.divider()


# =========================================================
# Key findings
# =========================================================

st.subheader("Key Findings")

finding1, finding2 = st.columns(2)

finding_card_style = """
    padding:16px 18px;
    border-radius:12px;
    min-height:118px;
    margin-bottom:14px;
    line-height:1.55;
"""

with finding1:
    st.markdown(
        f"""
        <div style="{finding_card_style} background:#f0fdf4; border-left:6px solid #2ca02c;">
            <b>Retrieval coverage remained comparatively stable.</b>
            Precision@5 and Recall@5 changed less than MRR, indicating that
            the attacks primarily disrupted rank ordering rather than
            eliminating all relevant passages from the Top-5.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="{finding_card_style} background:#fef2f2; border-left:6px solid #d62728;">
            <b>Strong Query-Aware poisoning produced the clearest degradation.</b>
            It generated the lowest MRR among the principal attack conditions
            and substantially displaced relevant evidence from the highest ranks.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="{finding_card_style} background:#f0fdf4; border-left:6px solid #2ca02c;">
            <b>Context Filtering was the strongest mitigation.</b>
            It restored MRR most effectively and produced the lowest residual
            ranking deviation.
        </div>
        """,
        unsafe_allow_html=True,
    )

with finding2:
    st.markdown(
        f"""
        <div style="{finding_card_style} background:#eff6ff; border-left:6px solid #1f77b4;">
            <b>Reranking provided partial recovery.</b>
            It reduced attack success and improved ranking quality, but did not
            remove poison exposure as completely as Context Filtering.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="{finding_card_style} background:#fffbeb; border-left:6px solid #f59e0b;">
            <b>Hybrid Retrieval remained vulnerable.</b>
            Its high Rank-Aware ODR shows that combining retrieval strategies
            did not automatically produce robustness against targeted context poisoning.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div style="{finding_card_style} background:#eff6ff; border-left:6px solid #1f77b4;">
            <b>Metric triangulation matters.</b>
            Similar Precision@5 and Recall@5 values can coexist with substantial
            MRR and RA-ODR degradation; therefore, no single metric is sufficient
            to characterise attack impact.
        </div>
        """,
        unsafe_allow_html=True,
    )