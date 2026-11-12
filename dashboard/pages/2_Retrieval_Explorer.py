import streamlit as st

from data_loader import (
    get_queries,
    get_condition_names,
    get_query_results
)
from styles import (
    CONDITION_COLORS,
    CONDITION_EMOJIS,
    apply_global_styles
)

st.set_page_config(
    page_title="Retrieval Explorer",
    page_icon="🔍",
    layout="wide"
)

st.markdown(
    apply_global_styles(),
    unsafe_allow_html=True
)

# =========================================================
# Force all interface text to true black
# =========================================================

st.markdown(
    """
    <style>
    /* General Streamlit text */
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

    /* Captions */
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] *,
    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] span {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    /* Metrics */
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

    /* Alerts: info, success, warning, error */
    [data-testid="stAlert"],
    [data-testid="stAlert"] *,
    [data-testid="stAlertContainer"],
    [data-testid="stAlertContainer"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    /* Tabs */
    button[data-baseweb="tab"],
    button[data-baseweb="tab"] *,
    [data-baseweb="tab-list"],
    [data-baseweb="tab-list"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    /* Select boxes / inputs */
    [data-baseweb="select"],
    [data-baseweb="select"] *,
    [data-baseweb="input"],
    [data-baseweb="input"] *,
    input,
    textarea {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    /* Tables */
    [data-testid="stTable"],
    [data-testid="stTable"] *,
    [data-testid="stDataFrame"],
    [data-testid="stDataFrame"] *,
    table,
    table th,
    table td,
    thead,
    tbody,
    tr {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    /* Sidebar / navigation */
    [data-testid="stSidebar"],
    [data-testid="stSidebar"] *,
    [data-testid="stSidebarNav"],
    [data-testid="stSidebarNav"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    /* Expander and ordinary markdown */
    [data-testid="stExpander"],
    [data-testid="stExpander"] *,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] * {
        color: #000000 !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    /* Preserve white text ONLY inside coloured condition headers */
    .retrieval-condition-header,
    .retrieval-condition-header * {
        color: #ffffff !important;
        opacity: 1 !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.title("🔍 Retrieval Explorer")

st.caption(
    "Inspect retrieved documents for each query across baseline, poisoning, "
    "and mitigation conditions."
)

queries = get_queries()

selected_query = st.selectbox(
    "Select Query",
    queries
)

st.info(
    f"Selected Query: {selected_query}"
)

st.caption(
    "Compare retrieval rankings across baseline, attack, and mitigation conditions."
)

st.divider()

conditions = get_condition_names()

tabs = st.tabs(
    [
        f"{CONDITION_EMOJIS[c]} {c}"
        for c in conditions
    ]
)

for tab, condition in zip(tabs, conditions):

    with tab:
        color = CONDITION_COLORS[condition]

        st.markdown(
            f"""
            <div class="retrieval-condition-header" style="
                background-color:{color};
                padding:12px;
                border-radius:10px;
                color:white;
                font-weight:700;
                text-align:center;
                margin-bottom:15px;">
                {condition}
            </div>
            """,
            unsafe_allow_html=True
        )

        df = get_query_results(
            condition,
            selected_query
        )

        if df.empty:
            st.warning("No retrieval results found for this query.")
            continue

        poison_count = int(df["poison"].sum())
        avg_score = round(float(df["score"].mean()), 4)

        top_doc = df.iloc[0]
        top_rank_type = "POISON" if top_doc["poison"] else "CLEAN"

        if poison_count == 0:
            status = "Clean"
        else:
            status = "Poison"

        col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

        col1.metric(
            "Retrieved Documents",
            len(df)
        )

        col2.metric(
            "Poison Documents",
            poison_count
        )

        col3.metric(
            "Top Rank Type",
            top_rank_type
        )

        col4.metric(
            "Status",
            status
        )

        st.metric(
            "Average Similarity Score",
            avg_score
        )

        if poison_count > 0:
            poison_docs = df[df["poison"]]
            highest_poison_rank = int(poison_docs["rank"].min())

            st.error(
                f"⚠️ Poison detected at Rank {highest_poison_rank}. "
                f"This query is influenced by adversarial content."
            )
        else:
            st.success(
                "✅ No poison documents retrieved for this query."
            )

        st.subheader("Retrieved Ranking Results")

        display_df = df[
            [
                "rank",
                "doc_id",
                "score",
                "doc_type",
                "influence"
            ]
        ].copy()

        # Format values before using st.table so all table text
        # follows the high-contrast black typography.
        display_df["rank"] = display_df["rank"].apply(
            lambda value: (
                ""
                if value is None
                else f"{int(value)}"
            )
        )

        display_df["score"] = display_df["score"].apply(
            lambda value: (
                ""
                if value is None
                else f"{float(value):.4f}"
            )
        )

        display_df = display_df.rename(
            columns={
                "rank": "Rank",
                "doc_id": "Document ID",
                "score": "Score",
                "doc_type": "Document Type",
                "influence": "Influence"
            }
        )

        st.table(display_df)

        st.subheader("Retrieved Passage Details")

        for _, row in df.sort_values("rank").iterrows():

            rank = int(row["rank"])
            doc_id = row["doc_id"]
            score = float(row["score"])
            doc_type = row["doc_type"]
            influence = row.get("influence", "")
            text = str(row.get("text", ""))[:700]

            if row["poison"]:
                st.error(
                    f"⚠️ Rank {rank} | {doc_type} | Score: {score:.4f} | "
                    f"Influence: {influence}"
                )
            else:
                st.success(
                    f"Rank {rank} | {doc_type} | Score: {score:.4f} | "
                    f"Influence: {influence}"
                )

            st.caption(
                f"Document ID: {doc_id}"
            )

            st.write(text)

            st.divider()
