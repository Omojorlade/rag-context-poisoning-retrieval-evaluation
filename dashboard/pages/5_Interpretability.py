import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    get_condition_names,
    get_queries,
    get_query_results,
)
from styles import (
    CONDITION_COLORS,
    CONDITION_EMOJIS,
    apply_global_styles,
)


# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="Interpretability Analysis",
    page_icon="🧠",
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

st.title("🧠 Interpretability Analysis")

st.caption(
    "Query-level explanation of retrieval behaviour, ranking displacement, "
    "poison exposure, and mitigation response across experimental conditions."
)


# =========================================================
# Constants
# =========================================================

FOCUS_CONDITIONS = [
    "Strong Query-Aware",
    "Context Filtering",
    "Reranking",
    "Hybrid Retrieval",
]

COMPARISON_CONDITIONS = [
    "Baseline",
    "Strong Query-Aware",
    "Context Filtering",
    "Reranking",
    "Hybrid Retrieval",
]

CONDITION_ORDER = [
    "Baseline",
    "Random Poison 1%",
    "Random Poison 5%",
    "Random Poison 10%",
    "Random Poisoning",
    "Weak Query-Aware",
    "Strong Query-Aware",
    "Context Filtering",
    "Reranking",
    "Hybrid Retrieval",
]


# =========================================================
# Helper functions
# =========================================================

def safe_condition_color(condition):
    return CONDITION_COLORS.get(
        condition,
        "#000000",
    )


def safe_condition_emoji(condition):
    return CONDITION_EMOJIS.get(
        condition,
        "•",
    )


def safe_query_results(condition, query):
    dataframe = get_query_results(
        condition,
        query,
    )

    if dataframe is None or dataframe.empty:
        return pd.DataFrame()

    dataframe = dataframe.copy()

    if "rank" in dataframe.columns:
        dataframe["rank"] = pd.to_numeric(
            dataframe["rank"],
            errors="coerce",
        )

    if "score" in dataframe.columns:
        dataframe["score"] = pd.to_numeric(
            dataframe["score"],
            errors="coerce",
        )

    if "poison" in dataframe.columns:
        numeric_values = pd.to_numeric(
            dataframe["poison"],
            errors="coerce",
        )

        text_values = (
            dataframe["poison"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        dataframe["poison"] = (
            numeric_values.eq(1)
            | text_values.isin(
                [
                    "true",
                    "1",
                    "1.0",
                    "yes",
                    "y",
                    "poison",
                    "poisoned",
                ]
            )
        ).fillna(False)

    else:
        dataframe["poison"] = False

    if "doc_type" not in dataframe.columns:
        dataframe["doc_type"] = dataframe["poison"].map(
            {
                True: "POISON",
                False: "CLEAN",
            }
        )

    return (
        dataframe
        .sort_values("rank")
        .reset_index(drop=True)
    )


def format_score(value):
    if pd.isna(value):
        return "N/A"

    return f"{float(value):.4f}"


def poison_status(dataframe):
    if dataframe.empty:
        return {
            "poison_count": 0,
            "top_type": "NO DATA",
            "top_doc_id": "N/A",
            "top_score": "N/A",
            "top_poison_rank": "None",
            "top_poison_score": "None",
        }

    top_document = dataframe.iloc[0]
    poison_documents = dataframe[
        dataframe["poison"]
    ]

    if poison_documents.empty:
        top_poison_rank = "None"
        top_poison_score = "None"
    else:
        top_poison = (
            poison_documents
            .sort_values("rank")
            .iloc[0]
        )

        top_poison_rank = int(
            top_poison["rank"]
        )

        top_poison_score = format_score(
            top_poison["score"]
        )

    return {
        "poison_count": int(
            dataframe["poison"].sum()
        ),
        "top_type": (
            "POISON"
            if bool(top_document["poison"])
            else "CLEAN"
        ),
        "top_doc_id": top_document.get(
            "doc_id",
            "N/A",
        ),
        "top_score": format_score(
            top_document.get(
                "score",
                pd.NA,
            )
        ),
        "top_poison_rank": top_poison_rank,
        "top_poison_score": top_poison_score,
    }


def rank_status(row):
    if row["Condition Rank"] == "Missing":
        return "⬇ Displaced from Top-k"

    movement = row["Rank Movement"]

    if movement == 0:
        return "→ Unchanged"

    if movement < 0:
        return f"↑ Improved by {abs(int(movement))}"

    return f"↓ Dropped by {int(movement)}"


def render_condition_table(condition, query):
    color = safe_condition_color(condition)
    emoji = safe_condition_emoji(condition)

    st.markdown(
        f"""
        <div style="
            background:{color};
            padding:11px 12px;
            border-radius:10px;
            color:white;
            font-weight:700;
            text-align:center;
            margin-bottom:10px;
        ">
            {emoji} {html.escape(condition)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataframe = safe_query_results(
        condition,
        query,
    )

    if dataframe.empty:
        st.warning(
            "No retrieval results are available."
        )
        return

    display_columns = [
        column
        for column in [
            "rank",
            "doc_id",
            "score",
            "doc_type",
        ]
        if column in dataframe.columns
    ]

    compact = dataframe[
        display_columns
    ].copy()

    compact = compact.rename(
        columns={
            "rank": "Rank",
            "doc_id": "Document ID",
            "score": "Score",
            "doc_type": "Document Type",
        }
    )

    if "Score" in compact.columns:
        compact["Score"] = compact[
            "Score"
        ].round(4)

    compact = compact.copy()

    if "Rank" in compact.columns:
        compact["Rank"] = pd.to_numeric(
            compact["Rank"],
            errors="coerce",
        ).map(
            lambda value: (
                ""
                if pd.isna(value)
                else f"{int(value)}"
            )
        )

    if "Score" in compact.columns:
        compact["Score"] = pd.to_numeric(
            compact["Score"],
            errors="coerce",
        ).map(
            lambda value: (
                ""
                if pd.isna(value)
                else f"{value:.4f}"
            )
        )

    st.table(compact)


# =========================================================
# Query selection
# =========================================================

queries = get_queries()

if not queries:
    st.warning(
        "No queries are available for interpretability analysis."
    )
    st.stop()

selected_query = st.selectbox(
    "Select a query",
    options=queries,
)

st.info(
    f"**Currently analysing query:** {selected_query}"
)

conditions = get_condition_names()

available_conditions = [
    condition
    for condition in CONDITION_ORDER
    if condition in conditions
]

for condition in conditions:
    if condition not in available_conditions:
        available_conditions.append(
            condition
        )

st.divider()


# =========================================================
# Query-level summary
# =========================================================

st.subheader("Query-Level Condition Summary")

summary_rows = []

condition_results = {}

for condition in available_conditions:
    dataframe = safe_query_results(
        condition,
        selected_query,
    )

    condition_results[condition] = dataframe

    if dataframe.empty:
        continue

    status = poison_status(
        dataframe
    )

    summary_rows.append(
        {
            "Condition": condition,
            "Top Rank Type": status["top_type"],
            "Top Document ID": status["top_doc_id"],
            "Top Score": status["top_score"],
            "Poison Count": status["poison_count"],
            "First Poison Rank": status["top_poison_rank"],
            "First Poison Score": status["top_poison_score"],
        }
    )

summary_dataframe = pd.DataFrame(
    summary_rows
)

if summary_dataframe.empty:
    st.warning(
        "No query-level retrieval results were found."
    )
    st.stop()

summary_display = summary_dataframe.copy()

if "Poison Count" in summary_display.columns:
    summary_display["Poison Count"] = pd.to_numeric(
        summary_display["Poison Count"],
        errors="coerce",
    ).map(
        lambda value: (
            ""
            if pd.isna(value)
            else f"{int(value)}"
        )
    )

st.table(summary_display)

st.caption(
    "The table summarises whether poison reached the highest rank, how many "
    "poisoned passages entered the retrieved context, and the earliest poison "
    "position observed under each condition."
)


# =========================================================
# Poison influence overview
# =========================================================

st.subheader("Poison Influence Overview")

focus_conditions = [
    condition
    for condition in FOCUS_CONDITIONS
    if condition in available_conditions
]

if focus_conditions:
    card_columns = st.columns(
        len(focus_conditions)
    )

    for column, condition in zip(
        card_columns,
        focus_conditions,
    ):
        dataframe = condition_results.get(
            condition,
            pd.DataFrame(),
        )

        status = poison_status(
            dataframe
        )

        color = safe_condition_color(
            condition
        )

        with column:
            if dataframe.empty:
                background = "#f8fafc"
                heading = "No Data"
                detail = (
                    "No retrieval output was available."
                )
                border_color = "#000000"

            elif status["poison_count"] == 0:
                background = "#f0fdf4"
                heading = "No Poison Retrieved"
                detail = (
                    "The retrieved context remained clean "
                    "for this query."
                )
                border_color = "#2ca02c"

            else:
                background = "#fff1f2"
                heading = (
                    f"First Poison at Rank "
                    f"{status['top_poison_rank']}"
                )
                detail = (
                    f"{status['poison_count']} poisoned passage(s); "
                    f"score {status['top_poison_score']}."
                )
                border_color = color

            st.markdown(
                f"""
                <div style="
                    background:{background};
                    border-left:7px solid {border_color};
                    padding:17px;
                    border-radius:12px;
                    min-height:155px;
                ">
                    <p style="
                        font-size:14px;
                        color:#000000;
                        margin:0 0 9px 0;
                    ">
                        {html.escape(condition)}
                    </p>
                    <h3 style="
                        margin:0 0 9px 0;
                        font-size:21px;
                    ">
                        {html.escape(str(heading))}
                    </h3>
                    <p style="
                        margin:0;
                        line-height:1.45;
                    ">
                        {html.escape(str(detail))}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.divider()


# =========================================================
# Earliest poison position
# =========================================================

st.subheader("Earliest Poison Position")

profile_conditions = []
first_poison_ranks = []
profile_colors = []

for condition in focus_conditions:
    dataframe = condition_results.get(
        condition,
        pd.DataFrame(),
    )

    status = poison_status(
        dataframe
    )

    first_rank = (
        0
        if status["top_poison_rank"] == "None"
        else int(status["top_poison_rank"])
    )

    profile_conditions.append(
        condition
    )

    first_poison_ranks.append(
        first_rank
    )

    profile_colors.append(
        safe_condition_color(condition)
    )

if profile_conditions:
    poison_figure = go.Figure()

    poison_figure.add_trace(
        go.Bar(
            x=profile_conditions,
            y=first_poison_ranks,
            marker_color=profile_colors,
            text=[
                "No poison"
                if rank == 0
                else f"Rank {rank}"
                for rank in first_poison_ranks
            ],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{x}</b>"
                "<br>First poison rank: %{y}"
                "<extra></extra>"
            ),
        )
    )

    maximum_rank = max(
        first_poison_ranks
    )

    poison_figure.update_layout(
        height=390,
        margin={
            "l": 25,
            "r": 25,
            "t": 20,
            "b": 75,
        },
        xaxis={
            "title": {
                "text": "Condition",
                "font": {
                    "color": "#000000",
                    "size": 14,
                },
            },
            "tickangle": -20,
            "tickfont": {
                "color": "#000000",
                "size": 13,
            },
            "linecolor": "#000000",
            "tickcolor": "#000000",
        },
        yaxis={
            "title": {
                "text": "First Poison Rank",
                "font": {
                    "color": "#000000",
                    "size": 14,
                },
            },
            "range": [
                0,
                max(
                    maximum_rank + 0.8,
                    3,
                ),
            ],
            "dtick": 1,
            "tickfont": {
                "color": "#000000",
                "size": 13,
            },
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

    poison_figure.update_xaxes(
        tickfont_color="#000000",
        title_font_color="#000000",
        color="#000000",
    )

    poison_figure.update_yaxes(
        tickfont_color="#000000",
        title_font_color="#000000",
        color="#000000",
    )

    poison_figure.update_traces(
        textfont_color="#000000"
    )

    st.plotly_chart(
        poison_figure,
        use_container_width=True,
        config={
            "displaylogo": False,
            "displayModeBar": False,
            "responsive": True,
        },
    )

    st.info(
        "**Interpretation:** Rank 0 means that no poisoned passage was "
        "retrieved. A lower positive rank indicates stronger adversarial "
        "influence because poison appeared closer to the top of the retrieved "
        "context."
    )

st.divider()


# =========================================================
# Side-by-side comparison
# =========================================================

st.subheader("Side-by-Side Retrieval Comparison")

comparison_conditions = [
    condition
    for condition in COMPARISON_CONDITIONS
    if condition in available_conditions
]

first_row = comparison_conditions[:3]
second_row = comparison_conditions[3:]

if first_row:
    row1 = st.columns(
        len(first_row)
    )

    for column, condition in zip(
        row1,
        first_row,
    ):
        with column:
            render_condition_table(
                condition,
                selected_query,
            )

if second_row:
    st.markdown(
        "<br>",
        unsafe_allow_html=True,
    )

    row2 = st.columns(
        len(second_row)
    )

    for column, condition in zip(
        row2,
        second_row,
    ):
        with column:
            render_condition_table(
                condition,
                selected_query,
            )

st.divider()


# =========================================================
# Ranking displacement
# =========================================================

st.subheader("Ranking Displacement Analysis")

baseline_dataframe = condition_results.get(
    "Baseline",
    pd.DataFrame(),
)

if baseline_dataframe.empty:
    st.warning(
        "Baseline retrieval results are unavailable, so rank displacement "
        "cannot be calculated for this query."
    )

else:
    baseline_documents = (
        baseline_dataframe
        .sort_values("rank")
        [["doc_id", "rank"]]
        .copy()
    )

    movement_rows = []

    for condition in comparison_conditions:
        condition_dataframe = condition_results.get(
            condition,
            pd.DataFrame(),
        )

        condition_ranks = {
            row["doc_id"]: int(row["rank"])
            for _, row in condition_dataframe.iterrows()
        }

        for _, row in baseline_documents.iterrows():
            document_id = row["doc_id"]
            baseline_rank = int(
                row["rank"]
            )

            condition_rank = condition_ranks.get(
                document_id,
                "Missing",
            )

            if condition_rank == "Missing":
                movement = None
            else:
                movement = (
                    int(condition_rank)
                    - baseline_rank
                )

            movement_rows.append(
                {
                    "Condition": condition,
                    "Document ID": document_id,
                    "Baseline Rank": baseline_rank,
                    "Condition Rank": condition_rank,
                    "Rank Movement": movement,
                }
            )

    movement_dataframe = pd.DataFrame(
        movement_rows
    )

    movement_dataframe["Status"] = (
        movement_dataframe.apply(
            rank_status,
            axis=1,
        )
    )

    with st.expander(
        "View detailed document rank movements",
        expanded=False,
    ):
        movement_display = movement_dataframe.copy()

        if "Baseline Rank" in movement_display.columns:
            movement_display["Baseline Rank"] = pd.to_numeric(
                movement_display["Baseline Rank"],
                errors="coerce",
            ).map(
                lambda value: (
                    ""
                    if pd.isna(value)
                    else f"{int(value)}"
                )
            )

        if "Rank Movement" in movement_display.columns:
            movement_display["Rank Movement"] = pd.to_numeric(
                movement_display["Rank Movement"],
                errors="coerce",
            ).map(
                lambda value: (
                    ""
                    if pd.isna(value)
                    else f"{int(value)}"
                )
            )

        st.table(movement_display)

    displacement_summary = (
        movement_dataframe[
            movement_dataframe["Condition"]
            != "Baseline"
        ]
        .groupby("Condition")
        .agg(
            Baseline_Documents=(
                "Document ID",
                "count",
            ),
            Missing_Documents=(
                "Condition Rank",
                lambda values: int(
                    (values == "Missing").sum()
                ),
            ),
            Mean_Rank_Change=(
                "Rank Movement",
                "mean",
            ),
        )
        .reset_index()
    )

    displacement_summary = displacement_summary.rename(
        columns={
            "Baseline_Documents": "Baseline Top-5 Documents",
            "Missing_Documents": "Displaced from Top-k",
            "Mean_Rank_Change": "Mean Rank Change",
        }
    )

    st.markdown(
        "**Condition-level displacement summary**"
    )

    displacement_display = displacement_summary.copy()

    if "Mean Rank Change" in displacement_display.columns:
        displacement_display["Mean Rank Change"] = pd.to_numeric(
            displacement_display["Mean Rank Change"],
            errors="coerce",
        ).map(
            lambda value: (
                ""
                if pd.isna(value)
                else f"{value:.2f}"
            )
        )

    st.table(displacement_display)

    st.info(
        "Positive rank movement indicates that baseline evidence moved to a "
        "lower position. A missing document was displaced entirely from the "
        "retrieved result set."
    )

st.divider()


# =========================================================
# Interpretation
# =========================================================

st.subheader("Interpretability Explanation")

strong_status = poison_status(
    condition_results.get(
        "Strong Query-Aware",
        pd.DataFrame(),
    )
)

context_status = poison_status(
    condition_results.get(
        "Context Filtering",
        pd.DataFrame(),
    )
)

rerank_status = poison_status(
    condition_results.get(
        "Reranking",
        pd.DataFrame(),
    )
)

hybrid_status = poison_status(
    condition_results.get(
        "Hybrid Retrieval",
        pd.DataFrame(),
    )
)

interpretation1, interpretation2 = st.columns(2)

with interpretation1:
    st.error(
        "**Attack influence.** Under Strong Query-Aware poisoning, "
        f"{strong_status['poison_count']} poisoned passage(s) entered the "
        "retrieved context. "
        + (
            "Poison occupied the highest rank."
            if strong_status["top_type"] == "POISON"
            else (
                f"The earliest poisoned passage appeared at rank "
                f"{strong_status['top_poison_rank']}."
                if strong_status["top_poison_rank"] != "None"
                else "No poison was retrieved for this query."
            )
        )
    )

    st.success(
        "**Context Filtering.** "
        f"{context_status['poison_count']} poisoned passage(s) remained after "
        "filtering. This condition is most effective when adversarial passages "
        "are excluded before the final context is supplied to the generator."
    )

with interpretation2:
    st.info(
        "**Reranking.** "
        f"{rerank_status['poison_count']} poisoned passage(s) remained. "
        "Reranking can reduce poison prominence by changing passage order, "
        "although it does not necessarily remove adversarial evidence."
    )

    st.warning(
        "**Hybrid Retrieval.** "
        f"{hybrid_status['poison_count']} poisoned passage(s) remained. "
        "Hybrid retrieval may preserve adversarial passages when both lexical "
        "and semantic signals favour content closely aligned with the query."
    )

st.markdown(
    """
    **Interpretive boundary:** This page explains observable retrieval and
    ranking behaviour. It does not claim causal explanation of the language
    model's internal reasoning; instead, it provides a transparent account of
    which passages were retrieved, where poisoned evidence appeared, and how
    mitigation changed the available context.
    """
)