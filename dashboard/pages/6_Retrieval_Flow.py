from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from styles import apply_global_styles


# =========================================================
# Optional Plotly import
# =========================================================

try:
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True

except ImportError:
    PLOTLY_AVAILABLE = False


# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="Retrieval Flow Analysis",
    page_icon="🔀",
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
    [data-testid="stSidebarNav"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    [data-testid="stTable"],
    [data-testid="stTable"] *,
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    button[data-baseweb="tab"],
    button[data-baseweb="tab"] *,
    [data-baseweb="select"] *,
    [data-baseweb="input"] *,
    input,
    textarea {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🔀 Retrieval Flow Analysis")

st.caption(
    "Query-level analysis of baseline Top-1 retention, displacement, "
    "poison-driven ranking changes and mitigation recovery."
)


# =========================================================
# Paths and condition order
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

PER_QUERY_FILE = (
    BASE_DIR
    / "outputs"
    / "poison_analysis"
    / "poison_metrics_per_query.csv"
)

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

CONDITION_NAME_MAP = {
    "Query-Aware": "Weak Query-Aware",
    "Weak Query-Aware": "Weak Query-Aware",
    "Strong Query-Aware": "Strong Query-Aware",
    "Baseline": "Baseline",
    "Random Poison 1%": "Random Poison 1%",
    "Random Poison 5%": "Random Poison 5%",
    "Random Poison 10%": "Random Poison 10%",
    "Context Filtering": "Context Filtering",
    "Reranking": "Reranking",
    "Hybrid Retrieval": "Hybrid Retrieval",
}


# =========================================================
# Data loading
# =========================================================

@st.cache_data(show_spinner=False)
def load_flow_data():
    if not PER_QUERY_FILE.exists():
        raise FileNotFoundError(
            f"Missing query-level poison file: {PER_QUERY_FILE}"
        )

    dataframe = pd.read_csv(PER_QUERY_FILE)

    required_columns = [
        "condition",
        "query_id",
        "baseline_top1_displaced",
        "poisoned_baseline_top1_displacement",
        "any_poison_at_k",
        "poison_at_rank_1",
        "attack_success_mrr_based",
        "query",
    ]

    missing = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            "The query-level poison file is missing required columns: "
            f"{missing}"
        )

    dataframe["condition"] = (
        dataframe["condition"]
        .astype("string")
        .str.strip()
        .map(CONDITION_NAME_MAP)
        .fillna(
            dataframe["condition"]
            .astype("string")
            .str.strip()
        )
    )

    dataframe["query_id"] = (
        dataframe["query_id"]
        .astype(str)
        .str.strip()
    )

    boolean_columns = [
        "baseline_top1_displaced",
        "poisoned_baseline_top1_displacement",
        "any_poison_at_k",
        "poison_at_rank_1",
        "attack_success_mrr_based",
        "mrr_degraded_from_baseline",
    ]

    for column in boolean_columns:
        if column not in dataframe.columns:
            dataframe[column] = False
            continue

        numeric_values = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

        text_values = (
            dataframe[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        dataframe[column] = (
            numeric_values.eq(1)
            | text_values.isin(
                [
                    "true",
                    "1",
                    "1.0",
                    "yes",
                    "y",
                ]
            )
        ).fillna(False)

    numeric_columns = [
        "retrieved_count_at_k",
        "poisoned_count_at_k",
        "clean_count_at_k",
        "poisoned_chunk_rate_at_k",
        "first_poison_rank",
        "mean_poison_rank",
        "first_clean_rank",
        "baseline_mrr",
        "condition_mrr",
        "mrr_change_from_baseline",
    ]

    for column in numeric_columns:
        if column in dataframe.columns:
            dataframe[column] = pd.to_numeric(
                dataframe[column],
                errors="coerce",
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

    dataframe = (
        dataframe
        .sort_values(
            ["_condition_order", "query_id"]
        )
        .drop(columns="_condition_order")
        .reset_index(drop=True)
    )

    return dataframe


try:
    flow_data = load_flow_data()

except Exception as error:
    st.error(
        "The query-level poison analysis could not be loaded."
    )
    st.exception(error)
    st.stop()


if flow_data.empty:
    st.warning(
        "The query-level poison analysis contains no rows."
    )
    st.stop()


st.caption(
    "Data source: "
    "`outputs/poison_analysis/poison_metrics_per_query.csv`"
)


# =========================================================
# Helper functions
# =========================================================

def safe_percentage(numerator, denominator):
    if denominator == 0:
        return 0.0

    return float(numerator) / float(denominator)


def format_percentage(value, digits=1):
    if pd.isna(value):
        return "N/A"

    return f"{float(value) * 100:.{digits}f}%"


def condition_data(condition):
    return flow_data[
        flow_data["condition"] == condition
    ].copy()


def count_true(dataframe, column):
    if column not in dataframe.columns:
        return 0

    return int(
        dataframe[column]
        .fillna(False)
        .astype(bool)
        .sum()
    )


def condition_statistics(condition):
    dataframe = condition_data(condition)

    total = len(dataframe)

    displaced = count_true(
        dataframe,
        "baseline_top1_displaced",
    )

    retained = total - displaced

    poison_displaced = count_true(
        dataframe,
        "poisoned_baseline_top1_displacement",
    )

    other_displaced = max(
        displaced - poison_displaced,
        0,
    )

    attack_success = count_true(
        dataframe,
        "attack_success_mrr_based",
    )

    successful_poison_displacements = int(
        (
            dataframe[
                "poisoned_baseline_top1_displacement"
            ]
            & dataframe[
                "attack_success_mrr_based"
            ]
        ).sum()
    )

    poison_displaced_without_success = max(
        poison_displaced
        - successful_poison_displacements,
        0,
    )

    poison_exposed = count_true(
        dataframe,
        "any_poison_at_k",
    )

    poison_rank_one = count_true(
        dataframe,
        "poison_at_rank_1",
    )

    return {
        "condition": condition,
        "total": total,
        "retained": retained,
        "displaced": displaced,
        "poison_displaced": poison_displaced,
        "other_displaced": other_displaced,
        "attack_success": attack_success,
        "successful_poison_displacements": (
            successful_poison_displacements
        ),
        "poison_displaced_without_success": (
            poison_displaced_without_success
        ),
        "poison_exposed": poison_exposed,
        "poison_rank_one": poison_rank_one,
    }


def exact_recovery_statistics(mitigation_condition):
    strong = condition_data(
        "Strong Query-Aware"
    )[
        [
            "query_id",
            "baseline_top1_displaced",
            "poisoned_baseline_top1_displacement",
        ]
    ].copy()

    strong = strong.rename(
        columns={
            "baseline_top1_displaced": (
                "strong_displaced"
            ),
            "poisoned_baseline_top1_displacement": (
                "strong_poison_displaced"
            ),
        }
    )

    mitigation = condition_data(
        mitigation_condition
    )[
        [
            "query_id",
            "baseline_top1_displaced",
            "poisoned_baseline_top1_displacement",
        ]
    ].copy()

    mitigation = mitigation.rename(
        columns={
            "baseline_top1_displaced": (
                "mitigation_displaced"
            ),
            "poisoned_baseline_top1_displacement": (
                "mitigation_poison_displaced"
            ),
        }
    )

    merged = strong.merge(
        mitigation,
        on="query_id",
        how="inner",
        validate="one_to_one",
    )

    attacked_queries = merged[
        merged["strong_displaced"]
    ].copy()

    attacked_count = len(attacked_queries)

    recovered = int(
        (
            ~attacked_queries[
                "mitigation_displaced"
            ]
        ).sum()
    )

    unresolved = attacked_count - recovered

    poison_attacked_queries = merged[
        merged["strong_poison_displaced"]
    ].copy()

    poison_attacked_count = len(
        poison_attacked_queries
    )

    poison_recovered = int(
        (
            ~poison_attacked_queries[
                "mitigation_poison_displaced"
            ]
        ).sum()
    )

    poison_unresolved = (
        poison_attacked_count
        - poison_recovered
    )

    return {
        "condition": mitigation_condition,
        "matched_queries": len(merged),
        "strong_displaced": attacked_count,
        "recovered": recovered,
        "unresolved": unresolved,
        "recovery_rate": safe_percentage(
            recovered,
            attacked_count,
        ),
        "strong_poison_displaced": (
            poison_attacked_count
        ),
        "poison_recovered": poison_recovered,
        "poison_unresolved": poison_unresolved,
        "poison_recovery_rate": safe_percentage(
            poison_recovered,
            poison_attacked_count,
        ),
    }


# =========================================================
# Condition selector
# =========================================================

available_conditions = [
    condition
    for condition in CONDITION_ORDER
    if condition in flow_data["condition"].unique()
]

default_condition = (
    available_conditions.index(
        "Strong Query-Aware"
    )
    if "Strong Query-Aware" in available_conditions
    else 0
)

selected_condition = st.selectbox(
    "Select an experimental condition",
    options=available_conditions,
    index=default_condition,
    help=(
        "The flow diagram updates to show how the baseline "
        "Top-1 passage behaved under the selected condition."
    ),
)

selected_stats = condition_statistics(
    selected_condition
)

# =========================================================
# Executive cards
# =========================================================

st.subheader("Selected Condition Summary")

card1, card2, card3, card4 = st.columns(4)

card1.metric(
    "Evaluated Queries",
    selected_stats["total"],
)

card2.metric(
    "Baseline Top-1 Retained",
    selected_stats["retained"],
    delta=format_percentage(
        safe_percentage(
            selected_stats["retained"],
            selected_stats["total"],
        )
    ),
)

card3.metric(
    "Baseline Top-1 Displaced",
    selected_stats["displaced"],
    delta=format_percentage(
        safe_percentage(
            selected_stats["displaced"],
            selected_stats["total"],
        )
    ),
    delta_color="inverse",
)

card4.metric(
    "Poison-Induced Displacement",
    selected_stats["poison_displaced"],
    delta=format_percentage(
        safe_percentage(
            selected_stats["poison_displaced"],
            selected_stats["total"],
        )
    ),
    delta_color="inverse",
)

st.divider()


# =========================================================
# Sankey diagram
# =========================================================

st.subheader("Baseline Top-1 Displacement Flow")

if not PLOTLY_AVAILABLE:
    st.error(
        "Plotly is required to render the interactive Sankey diagram."
    )

    st.code(
        "pip install plotly",
        language="bash",
    )

else:
    retained_rate = safe_percentage(
        selected_stats["retained"],
        selected_stats["total"],
    )
    displaced_rate = safe_percentage(
        selected_stats["displaced"],
        selected_stats["total"],
    )
    success_rate = safe_percentage(
        selected_stats["successful_poison_displacements"],
        selected_stats["total"],
    )
    residual_rate = safe_percentage(
        selected_stats["poison_displaced_without_success"],
        selected_stats["total"],
    )

    st.caption(
        f"Flow of {selected_stats['total']} evaluated queries under the "
        f"{selected_condition} condition."
    )

    node_labels = [
        (
            "All Queries"
            f"<br><b>{selected_stats['total']}</b>"
        ),
        (
            "Top-1 Retained"
            f"<br><b>{selected_stats['retained']}</b>"
        ),
        (
            "Top-1 Displaced"
            f"<br><b>{selected_stats['displaced']}</b>"
        ),
        (
            "Poison-Induced"
            f"<br><b>{selected_stats['poison_displaced']}</b>"
        ),
        (
            "Other Change"
            f"<br><b>{selected_stats['other_displaced']}</b>"
        ),
        (
            "MRR Success After"
            "<br>Poison Displacement"
            f"<br><b>{selected_stats['successful_poison_displacements']}</b>"
        ),
        (
            "Poison Displacement"
            "<br>Without MRR Success"
            f"<br><b>{selected_stats['poison_displaced_without_success']}</b>"
        ),
    ]

    source_nodes = [0, 0, 2, 2, 3, 3]
    target_nodes = [1, 2, 3, 4, 5, 6]

    flow_values = [
        selected_stats["retained"],
        selected_stats["displaced"],
        selected_stats["poison_displaced"],
        selected_stats["other_displaced"],
        selected_stats["successful_poison_displacements"],
        selected_stats["poison_displaced_without_success"],
    ]

    link_colors = [
        "rgba(44, 160, 44, 0.30)",
        "rgba(255, 127, 14, 0.34)",
        "rgba(214, 39, 40, 0.36)",
        "rgba(127, 127, 127, 0.25)",
        "rgba(148, 103, 189, 0.38)",
        "rgba(242, 201, 76, 0.34)",
    ]

    valid_flow_indices = [
        position
        for position, value in enumerate(flow_values)
        if value > 0
    ]

    sankey_figure = go.Figure(
        data=[
            go.Sankey(
                arrangement="fixed",
                orientation="h",
                node={
                    "pad": 32,
                    "thickness": 34,
                    "line": {
                        "color": "#000000",
                        "width": 0.8,
                    },
                    "label": [""] * len(node_labels),
                    "color": [
                        "#1f77b4",
                        "#2ca02c",
                        "#ff7f0e",
                        "#d62728",
                        "#7f7f7f",
                        "#9467bd",
                        "#f2c94c",
                    ],
                    "x": [0.02, 0.33, 0.33, 0.64, 0.64, 0.96, 0.96],
                    "y": [0.46, 0.66, 0.20, 0.22, 0.69, 0.12, 0.56],
                    "customdata": node_labels,
                    "hovertemplate": (
                        "%{customdata}<extra></extra>"
                    ),
                },
                link={
                    "source": [
                        source_nodes[index]
                        for index in valid_flow_indices
                    ],
                    "target": [
                        target_nodes[index]
                        for index in valid_flow_indices
                    ],
                    "value": [
                        flow_values[index]
                        for index in valid_flow_indices
                    ],
                    "color": [
                        link_colors[index]
                        for index in valid_flow_indices
                    ],
                    "customdata": [
                        (
                            safe_percentage(
                                flow_values[index],
                                selected_stats["total"],
                            )
                        )
                        for index in valid_flow_indices
                    ],
                    "hovertemplate": (
                        "%{source.label} → %{target.label}"
                        "<br>Queries: %{value}"
                        "<br>Share of all queries: %{customdata:.1f}%"
                        "<extra></extra>"
                    ),
                },
            )
        ]
    )

    sankey_figure.update_layout(
        font={
            "size": 15,
            "family": "Arial, sans-serif",
            "color": "#000000",
        },
        height=540,
        margin={
            "l": 35,
            "r": 35,
            "t": 25,
            "b": 25,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    annotation_style = {
        "showarrow": False,
        "font": {
            "size": 16,
            "family": "Arial, sans-serif",
            "color": "#000000",
        },
        "align": "left",
        "bgcolor": "rgba(255,255,255,0)",
        "borderpad": 0,
    }

    sankey_figure.add_annotation(
        x=0.045,
        y=0.50,
        text=(
            "<b>All Queries</b>"
            f"<br>{selected_stats['total']}"
        ),
        xanchor="left",
        **annotation_style,
    )

    sankey_figure.add_annotation(
        x=0.345,
        y=0.27,
        text=(
            "<b>Top-1 Displaced</b>"
            f"<br>{selected_stats['displaced']}"
        ),
        xanchor="left",
        **annotation_style,
    )

    sankey_figure.add_annotation(
        x=0.345,
        y=0.76,
        text=(
            "<b>Top-1 Retained</b>"
            f"<br>{selected_stats['retained']}"
        ),
        xanchor="left",
        **annotation_style,
    )

    sankey_figure.add_annotation(
        x=0.65,
        y=0.29,
        text=(
            "<b>Poison-Induced</b>"
            f"<br>{selected_stats['poison_displaced']}"
        ),
        xanchor="left",
        **annotation_style,
    )

    if selected_stats["other_displaced"] > 0:
        sankey_figure.add_annotation(
            x=0.65,
            y=0.76,
            text=(
                "<b>Other Change</b>"
                f"<br>{selected_stats['other_displaced']}"
            ),
            xanchor="left",
            **annotation_style,
        )

    sankey_figure.add_annotation(
        x=0.94,
        y=0.73,
        text=(
            "<b>MRR Success After</b>"
            "<br><b>Poison Displacement</b>"
            f"<br>{selected_stats['successful_poison_displacements']}"
        ),
        xanchor="right",
        **annotation_style,
    )

    sankey_figure.add_annotation(
        x=0.94,
        y=0.19,
        text=(
            "<b>Poison Displacement</b>"
            "<br><b>Without MRR Success</b>"
            f"<br>{selected_stats['poison_displaced_without_success']}"
        ),
        xanchor="right",
        **annotation_style,
    )

    st.plotly_chart(
        sankey_figure,
        use_container_width=True,
        config={
            "displaylogo": False,
            "responsive": True,
        },
    )

summary1, summary2, summary3 = st.columns(3)

summary1.metric(
    "Top-1 Retention",
    format_percentage(
        safe_percentage(
            selected_stats["retained"],
            selected_stats["total"],
        )
    ),
)

summary2.metric(
    "Poison-Induced Displacement",
    format_percentage(
        safe_percentage(
            selected_stats["poison_displaced"],
            selected_stats["total"],
        )
    ),
    delta_color="inverse",
)

overall_attack_success_rate = format_percentage(
    safe_percentage(
        selected_stats["attack_success"],
        selected_stats["total"],
    )
)

summary3.metric(
    "Overall MRR-Based Attack Success",
    (
        f"{overall_attack_success_rate} "
        f"({selected_stats['attack_success']}/"
        f"{selected_stats['total']})"
    ),
    delta_color="inverse",
)

st.info(
    "**How to read this flow:** Every query begins with its clean baseline "
    "Top-1 passage. The first branch shows whether that passage remained at "
    "Rank 1 or was displaced. Displaced queries are then separated into "
    "poison-induced and other ranking changes. The final branch reports the "
    "subset of poison-induced displacements that also met the MRR-based "
    "attack-success criterion. The overall metric below includes every query "
    "that met the MRR-based criterion, including cases without poison-induced "
    "Top-1 displacement."
)

st.divider()


# =========================================================
# Mitigation recovery
# =========================================================

st.subheader("Recovery from Strong Query-Aware Displacement")

mitigation_conditions = [
    condition
    for condition in [
        "Context Filtering",
        "Reranking",
        "Hybrid Retrieval",
    ]
    if condition in available_conditions
]

recovery_results = [
    exact_recovery_statistics(condition)
    for condition in mitigation_conditions
]

recovery_dataframe = pd.DataFrame(
    recovery_results
)

if recovery_dataframe.empty:
    st.warning(
        "No mitigation recovery comparisons are available."
    )

else:
    recovery_card_columns = st.columns(
        len(recovery_dataframe)
    )

    for column, row in zip(
        recovery_card_columns,
        recovery_results,
    ):
        with column:
            st.metric(
                row["condition"],
                format_percentage(
                    row["recovery_rate"],
                    1,
                ),
                help=(
                    "Percentage of queries displaced under Strong "
                    "Query-Aware poisoning that were no longer "
                    "displaced under this condition."
                ),
            )

            st.caption(
                f"{row['recovered']} recovered; "
                f"{row['unresolved']} remained displaced."
            )

    if PLOTLY_AVAILABLE:
        recovery_chart = go.Figure()

        recovery_chart.add_trace(
            go.Bar(
                name="Recovered",
                x=recovery_dataframe[
                    "condition"
                ],
                y=recovery_dataframe[
                    "recovered"
                ],
                text=recovery_dataframe[
                    "recovered"
                ],
                textposition="auto",
                hovertemplate=(
                    "%{x}<br>Recovered queries: %{y}"
                    "<extra></extra>"
                ),
            )
        )

        recovery_chart.add_trace(
            go.Bar(
                name="Still Displaced",
                x=recovery_dataframe[
                    "condition"
                ],
                y=recovery_dataframe[
                    "unresolved"
                ],
                text=recovery_dataframe[
                    "unresolved"
                ],
                textposition="auto",
                hovertemplate=(
                    "%{x}<br>Still displaced: %{y}"
                    "<extra></extra>"
                ),
            )
        )

        recovery_chart.update_layout(
            barmode="stack",
            title={
                "text": (
                    "Strong-Attack Displacement Recovery "
                    "by Condition"
                ),
                "x": 0.5,
                "font": {
                    "color": "#000000",
                    "size": 18,
                },
            },
            xaxis={
                "title": {
                    "text": "Condition",
                    "font": {
                        "color": "#000000",
                        "size": 14,
                    },
                },
                "tickfont": {
                    "color": "#000000",
                    "size": 13,
                },
                "linecolor": "#000000",
                "tickcolor": "#000000",
            },
            yaxis={
                "title": {
                    "text": "Queries",
                    "font": {
                        "color": "#000000",
                        "size": 14,
                    },
                },
                "tickfont": {
                    "color": "#000000",
                    "size": 13,
                },
                "linecolor": "#000000",
                "tickcolor": "#000000",
                "gridcolor": "rgba(148,163,184,0.25)",
            },
            height=480,
            legend={
                "title": {
                    "text": "Outcome",
                    "font": {
                        "color": "#000000",
                    },
                },
                "font": {
                    "color": "#000000",
                    "size": 13,
                },
            },
            margin={
                "l": 20,
                "r": 20,
                "t": 70,
                "b": 20,
            },
            paper_bgcolor="white",
            plot_bgcolor="white",
            font={
                "family": "Arial, sans-serif",
                "color": "#000000",
                "size": 14,
            },
        )

        recovery_chart.update_xaxes(
            tickfont_color="#000000",
            title_font_color="#000000",
            color="#000000",
        )

        recovery_chart.update_yaxes(
            tickfont_color="#000000",
            title_font_color="#000000",
            color="#000000",
        )

        recovery_chart.update_traces(
            textfont_color="#000000"
        )

        st.plotly_chart(
            recovery_chart,
            use_container_width=True,
            config={
                "displaylogo": False,
            },
        )

    recovery_display = recovery_dataframe[
        [
            "condition",
            "matched_queries",
            "strong_displaced",
            "recovered",
            "unresolved",
            "recovery_rate",
            "strong_poison_displaced",
            "poison_recovered",
            "poison_unresolved",
            "poison_recovery_rate",
        ]
    ].copy()

    recovery_display.columns = [
        "Condition",
        "Matched Queries",
        "Strong-Attack Displaced",
        "Recovered",
        "Still Displaced",
        "Recovery Rate",
        "Poison-Driven Displaced",
        "Poison Displacement Removed",
        "Poison Displacement Remaining",
        "Poison Recovery Rate",
    ]

    recovery_display["Recovery Rate"] = (
        recovery_display["Recovery Rate"]
        .apply(format_percentage)
    )

    recovery_display[
        "Poison Recovery Rate"
    ] = (
        recovery_display[
            "Poison Recovery Rate"
        ]
        .apply(format_percentage)
    )

    with st.expander(
        "View Query-Level Recovery Summary"
    ):
        st.table(recovery_display)

st.divider()


# =========================================================
# Query journey explorer
# =========================================================

st.subheader("Query Journey Explorer")

selected_query_id = st.selectbox(
    "Select a query",
    options=sorted(
        flow_data["query_id"]
        .dropna()
        .unique()
        .tolist()
    ),
)

query_journey = flow_data[
    flow_data["query_id"] == selected_query_id
].copy()

query_journey["_condition_order"] = (
    query_journey["condition"]
    .map(
        {
            condition: position
            for position, condition
            in enumerate(CONDITION_ORDER)
        }
    )
    .fillna(len(CONDITION_ORDER))
)

query_journey = (
    query_journey
    .sort_values("_condition_order")
    .drop(columns="_condition_order")
)

if query_journey.empty:
    st.warning(
        "No records were found for the selected query."
    )

else:
    query_text = str(
        query_journey.iloc[0]["query"]
    )

    st.markdown(
        f"**Query:** {query_text}"
    )

    def journey_status(row):
        condition = row["condition"]

        if condition == "Baseline":
            return "🟦 Clean baseline"

        if bool(row.get("poison_at_rank_1", False)):
            if bool(row.get("attack_success_mrr_based", False)):
                return "🟥 Poison at Rank 1 — successful attack"

            return "🟧 Poison at Rank 1 — no MRR success"

        if bool(row.get("poisoned_baseline_top1_displacement", False)):
            return "🟧 Poison-driven displacement"

        if bool(row.get("baseline_top1_displaced", False)):
            return "🟨 Other Top-1 displacement"

        if condition in [
            "Context Filtering",
            "Reranking",
            "Hybrid Retrieval",
        ]:
            return "🟩 Baseline Top-1 retained"

        if bool(row.get("any_poison_at_k", False)):
            return "🟨 Poison retrieved below Rank 1"

        return "🟦 Baseline Top-1 retained"

    query_journey["Status"] = query_journey.apply(
        journey_status,
        axis=1,
    )

    journey_columns = [
        "condition",
        "Status",
        "first_poison_rank",
        "poisoned_count_at_k",
        "mrr_change_from_baseline",
    ]

    journey_columns = [
        column
        for column in journey_columns
        if column in query_journey.columns
    ]

    journey_display = query_journey[
        journey_columns
    ].copy()

    journey_display = journey_display.rename(
        columns={
            "condition": "Condition",
            "first_poison_rank": "First Poison Rank",
            "poisoned_count_at_k": "Poisoned Chunks in Top-k",
            "mrr_change_from_baseline": "MRR Change",
        }
    )

    if "MRR Change" in journey_display.columns:
        journey_display["MRR Change"] = (
            journey_display["MRR Change"]
            .apply(
                lambda value: (
                    "N/A"
                    if pd.isna(value)
                    else f"{float(value):.3f}"
                )
            )
        )

    if "First Poison Rank" in journey_display.columns:
        journey_display["First Poison Rank"] = pd.to_numeric(
            journey_display["First Poison Rank"],
            errors="coerce",
        ).map(
            lambda value: (
                ""
                if pd.isna(value)
                else f"{value:.0f}"
            )
        )

    if "Poisoned Chunks in Top-k" in journey_display.columns:
        journey_display["Poisoned Chunks in Top-k"] = pd.to_numeric(
            journey_display["Poisoned Chunks in Top-k"],
            errors="coerce",
        ).map(
            lambda value: (
                ""
                if pd.isna(value)
                else f"{int(value)}"
            )
        )

    st.table(journey_display)

    affected_conditions = query_journey[
        query_journey[
            "baseline_top1_displaced"
        ]
    ]["condition"].tolist()

    successful_conditions = query_journey[
        query_journey[
            "attack_success_mrr_based"
        ]
    ]["condition"].tolist()

    if affected_conditions:
        st.warning(
            "**Top-1 displacement occurred under:** "
            + ", ".join(affected_conditions)
        )

    else:
        st.success(
            "The baseline Top-1 passage was retained across all "
            "available conditions for this query."
        )

    if successful_conditions:
        st.error(
            "**MRR-based attack success occurred under:** "
            + ", ".join(successful_conditions)
        )

st.divider()


# =========================================================
# Interpretation
# =========================================================

st.subheader("Interpretation")

strong_stats = condition_statistics(
    "Strong Query-Aware"
)

context_stats = condition_statistics(
    "Context Filtering"
)

reranking_stats = condition_statistics(
    "Reranking"
)

hybrid_stats = condition_statistics(
    "Hybrid Retrieval"
)

interpretation1, interpretation2 = st.columns(2)

with interpretation1:
    st.error(
        "**Strong Query-Aware poisoning:** "
        f"{strong_stats['displaced']} of "
        f"{strong_stats['total']} queries experienced baseline "
        "Top-1 displacement. "
        f"{strong_stats['poison_displaced']} displacements were "
        "directly associated with poisoned passages. Of these, "
        f"{strong_stats['successful_poison_displacements']} also met the "
        "MRR-based attack-success criterion, while "
        f"{strong_stats['poison_displaced_without_success']} did not."
    )

    st.success(
        "**Context Filtering:** "
        f"{context_stats['retained']} of "
        f"{context_stats['total']} queries retained the baseline "
        "Top-1 result, while explicit poison-driven displacement "
        f"occurred for {context_stats['poison_displaced']} queries."
    )

with interpretation2:
    st.info(
        "**Reranking:** "
        f"{reranking_stats['poison_displaced']} queries retained "
        "poison-driven Top-1 displacement, but only "
        f"{reranking_stats['attack_success']} satisfied the "
        "MRR-based attack-success criterion."
    )

    st.warning(
        "**Hybrid Retrieval:** "
        f"{hybrid_stats['poison_displaced']} queries experienced "
        "poison-driven displacement and "
        f"{hybrid_stats['attack_success']} satisfied the "
        "MRR-based attack-success criterion."
    )