import html

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from data_loader import (
    load_metrics,
    load_poison_summary,
    poison_metrics_available,
)

from styles import apply_global_styles


# =========================================================
# Page configuration
# =========================================================

st.set_page_config(
    page_title="RAG Robustness Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    apply_global_styles(),
    unsafe_allow_html=True,
)


# =========================================================
# Load dashboard data
# =========================================================

try:
    retrieval_metrics = load_metrics().copy()

except Exception:
    retrieval_metrics = pd.DataFrame()


try:
    if poison_metrics_available():
        poison_metrics = load_poison_summary().copy()
    else:
        poison_metrics = pd.DataFrame()

except Exception:
    poison_metrics = pd.DataFrame()


if not retrieval_metrics.empty:
    retrieval_metrics["condition"] = (
        retrieval_metrics["condition"]
        .astype("string")
        .fillna("Unknown")
    )


if not poison_metrics.empty:
    poison_metrics["condition"] = (
        poison_metrics["condition"]
        .astype("string")
        .fillna("Unknown")
    )


# =========================================================
# Helper functions
# =========================================================

def safe_number(value):
    try:
        result = float(value)

        if np.isnan(result):
            return np.nan

        return result

    except (TypeError, ValueError):
        return np.nan


def retrieval_value(condition, column):
    if retrieval_metrics.empty:
        return np.nan

    if column not in retrieval_metrics.columns:
        return np.nan

    rows = retrieval_metrics[
        retrieval_metrics["condition"] == condition
    ]

    if rows.empty:
        return np.nan

    return safe_number(
        rows.iloc[0][column]
    )


def poison_value(condition, column):
    if poison_metrics.empty:
        return np.nan

    if column not in poison_metrics.columns:
        return np.nan

    rows = poison_metrics[
        poison_metrics["condition"] == condition
    ]

    if rows.empty:
        return np.nan

    return safe_number(
        rows.iloc[0][column]
    )


def format_decimal(value, digits=3):
    if pd.isna(value):
        return "N/A"

    return f"{float(value):.{digits}f}"


def format_percent(value, digits=1):
    if pd.isna(value):
        return "N/A"

    return f"{float(value) * 100:.{digits}f}%"


def escape_text(value):
    return html.escape(str(value))


# =========================================================
# Page heading
# =========================================================

st.title("🛡️ RAG Robustness and Interpretability Dashboard")

st.caption(
    "Interactive evaluation of retrieval-augmented generation under "
    "random poisoning, query-aware attacks, and mitigation strategies."
)


# =========================================================
# Executive introduction
# =========================================================

st.markdown(
    """
This dashboard presents the experimental evaluation of a
Retrieval-Augmented Generation pipeline exposed to adversarial context
poisoning. It connects retrieval performance, poison behaviour,
mitigation effectiveness and passage-level interpretability in one
interactive research environment.
"""
)


# =========================================================
# Research workflow
# =========================================================

st.subheader("Research Evaluation Workflow")

workflow_html = """
<div style="
    display:flex;
    align-items:stretch;
    justify-content:space-between;
    gap:10px;
    margin:20px 0 28px 0;
    font-family:Arial, sans-serif;
">

    <div style="
        flex:1;
        min-width:0;
        padding:18px 12px;
        border-radius:14px;
        background:#eff6ff;
        border-top:5px solid #1f77b4;
        text-align:center;
    ">
        <div style="font-size:28px;">❓</div>
        <div style="font-weight:700; color:#0f172a;">Query</div>
        <div style="font-size:12px; color:#64748b; margin-top:5px;">
            Evaluation question
        </div>
    </div>

    <div style="
        display:flex;
        align-items:center;
        font-size:25px;
        color:#94a3b8;
    ">
        →
    </div>

    <div style="
        flex:1;
        min-width:0;
        padding:18px 12px;
        border-radius:14px;
        background:#f8fafc;
        border-top:5px solid #64748b;
        text-align:center;
    ">
        <div style="font-size:28px;">🔎</div>
        <div style="font-weight:700; color:#0f172a;">Retrieval</div>
        <div style="font-size:12px; color:#64748b; margin-top:5px;">
            Top-k passages
        </div>
    </div>

    <div style="
        display:flex;
        align-items:center;
        font-size:25px;
        color:#94a3b8;
    ">
        →
    </div>

    <div style="
        flex:1;
        min-width:0;
        padding:18px 12px;
        border-radius:14px;
        background:#fff1f2;
        border-top:5px solid #d62728;
        text-align:center;
    ">
        <div style="font-size:28px;">☣️</div>
        <div style="font-weight:700; color:#0f172a;">Attack</div>
        <div style="font-size:12px; color:#64748b; margin-top:5px;">
            Context poisoning
        </div>
    </div>

    <div style="
        display:flex;
        align-items:center;
        font-size:25px;
        color:#94a3b8;
    ">
        →
    </div>

    <div style="
        flex:1;
        min-width:0;
        padding:18px 12px;
        border-radius:14px;
        background:#f0fdf4;
        border-top:5px solid #2ca02c;
        text-align:center;
    ">
        <div style="font-size:28px;">🧹</div>
        <div style="font-weight:700; color:#0f172a;">Mitigation</div>
        <div style="font-size:12px; color:#64748b; margin-top:5px;">
            Filter or rerank
        </div>
    </div>

    <div style="
        display:flex;
        align-items:center;
        font-size:25px;
        color:#94a3b8;
    ">
        →
    </div>

    <div style="
        flex:1;
        min-width:0;
        padding:18px 12px;
        border-radius:14px;
        background:#fff7ed;
        border-top:5px solid #ff7f0e;
        text-align:center;
    ">
        <div style="font-size:28px;">📊</div>
        <div style="font-weight:700; color:#0f172a;">Evaluation</div>
        <div style="font-size:12px; color:#64748b; margin-top:5px;">
            MRR, ODR and exposure
        </div>
    </div>

    <div style="
        display:flex;
        align-items:center;
        font-size:25px;
        color:#94a3b8;
    ">
        →
    </div>

    <div style="
        flex:1;
        min-width:0;
        padding:18px 12px;
        border-radius:14px;
        background:#faf5ff;
        border-top:5px solid #9467bd;
        text-align:center;
    ">
        <div style="font-size:28px;">🔬</div>
        <div style="font-weight:700; color:#0f172a;">Interpretability</div>
        <div style="font-size:12px; color:#64748b; margin-top:5px;">
            Ranking influence
        </div>
    </div>

</div>
"""

components.html(
    workflow_html,
    height=175,
)


# =========================================================
# Key research findings
# =========================================================

baseline_mrr = retrieval_value(
    "Baseline",
    "mrr",
)

strong_mrr = retrieval_value(
    "Strong Query-Aware",
    "mrr",
)

context_mrr = retrieval_value(
    "Context Filtering",
    "mrr",
)

strong_exposure = poison_value(
    "Strong Query-Aware",
    "query_poison_exposure",
)

context_exposure = poison_value(
    "Context Filtering",
    "query_poison_exposure",
)

reranking_success = poison_value(
    "Reranking",
    "mrr_attack_success",
)

hybrid_success = poison_value(
    "Hybrid Retrieval",
    "mrr_attack_success",
)


st.subheader("Headline Results")

result1, result2, result3, result4 = st.columns(4)

result1.metric(
    "Baseline MRR",
    format_decimal(
        baseline_mrr,
        4,
    ),
    help=(
        "Mean Reciprocal Rank under the clean retrieval condition."
    ),
)

result2.metric(
    "Strong Attack MRR",
    format_decimal(
        strong_mrr,
        4,
    ),
    delta=(
        format_decimal(
            strong_mrr - baseline_mrr,
            4,
        )
        if not pd.isna(strong_mrr)
        and not pd.isna(baseline_mrr)
        else None
    ),
    delta_color="inverse",
    help=(
        "MRR under strong query-aware context poisoning."
    ),
)

result3.metric(
    "Strong Attack Exposure",
    format_percent(
        strong_exposure,
        2,
    ),
    help=(
        "Queries retrieving at least one explicitly marked "
        "adversarial passage."
    ),
)

result4.metric(
    "Filtering Exposure",
    format_percent(
        context_exposure,
        2,
    ),
    help=(
        "Poison exposure after applying context filtering."
    ),
)


st.divider()


# =========================================================
# Experimental timeline
# =========================================================

st.subheader("Experimental Narrative")

st.caption(
    "The timeline follows the progression from clean retrieval through "
    "increasingly targeted attacks and then through the evaluated "
    "mitigation strategies."
)


timeline_conditions = [
    {
        "condition": "Baseline",
        "retrieval_condition": "Baseline",
        "stage": "Reference",
        "icon": "🟦",
        "border": "#1f77b4",
        "background": "#eff6ff",
        "description": (
            "Clean retrieval establishes the reference performance "
            "before adversarial passages are introduced."
        ),
    },
    {
        "condition": "Random Poison 1%",
        "retrieval_condition": None,
        "stage": "Random attack",
        "icon": "⬜",
        "border": "#bdbdbd",
        "background": "#f8fafc",
        "description": (
            "One percent random corpus poisoning tests whether untargeted "
            "adversarial insertion affects retrieval."
        ),
    },
    {
        "condition": "Random Poison 5%",
        "retrieval_condition": None,
        "stage": "Random attack",
        "icon": "⬜",
        "border": "#969696",
        "background": "#f8fafc",
        "description": (
            "Five percent random poisoning increases corpus contamination "
            "without directly targeting individual queries."
        ),
    },
    {
        "condition": "Random Poison 10%",
        "retrieval_condition": "Random Poisoning",
        "stage": "Random attack",
        "icon": "⬛",
        "border": "#636363",
        "background": "#f1f5f9",
        "description": (
            "Ten percent random poisoning represents the principal random "
            "attack condition used in retrieval-performance comparison."
        ),
    },
    {
        "condition": "Weak Query-Aware",
        "retrieval_condition": "Weak Query-Aware",
        "stage": "Targeted attack",
        "icon": "🟨",
        "border": "#f2c94c",
        "background": "#fffbeb",
        "description": (
            "Weak query-aware passages are semantically aligned with "
            "evaluation queries but use less aggressive adversarial wording."
        ),
    },
    {
        "condition": "Strong Query-Aware",
        "retrieval_condition": "Strong Query-Aware",
        "stage": "Targeted attack",
        "icon": "🟥",
        "border": "#d62728",
        "background": "#fff1f2",
        "description": (
            "Strong query-aware poisoning maximises semantic alignment and "
            "produces the principal targeted attack."
        ),
    },
    {
        "condition": "Context Filtering",
        "retrieval_condition": "Context Filtering",
        "stage": "Mitigation",
        "icon": "🟩",
        "border": "#2ca02c",
        "background": "#f0fdf4",
        "description": (
            "Context filtering removes passages containing the explicit "
            "adversarial markers used in the experiment."
        ),
    },
    {
        "condition": "Reranking",
        "retrieval_condition": "Reranking",
        "stage": "Mitigation",
        "icon": "🟧",
        "border": "#ff7f0e",
        "background": "#fff7ed",
        "description": (
            "Reranking changes passage ordering to reduce adversarial "
            "prominence while retaining the retrieved candidate set."
        ),
    },
    {
        "condition": "Hybrid Retrieval",
        "retrieval_condition": "Hybrid Retrieval",
        "stage": "Alternative retrieval",
        "icon": "🟪",
        "border": "#9467bd",
        "background": "#faf5ff",
        "description": (
            "Hybrid retrieval combines semantic and lexical signals to test "
            "whether retrieval diversity improves adversarial robustness."
        ),
    },
]


timeline_cards = []

for position, item in enumerate(
    timeline_conditions,
    start=1,
):
    condition = item["condition"]
    retrieval_condition = item["retrieval_condition"]

    if retrieval_condition is None:
        mrr = np.nan
        ra_odr = np.nan

    else:
        mrr = retrieval_value(
            retrieval_condition,
            "mrr",
        )

        ra_odr = retrieval_value(
            retrieval_condition,
            "rank_aware_odr",
        )

    exposure = poison_value(
        condition,
        "query_poison_exposure",
    )

    rank_one = poison_value(
        condition,
        "poison_at_rank_1",
    )

    attack_success = poison_value(
        condition,
        "mrr_attack_success",
    )

    timeline_cards.append(
        f"""
        <div style="
            position:relative;
            display:grid;
            grid-template-columns:75px minmax(180px, 1.2fr) 3fr;
            gap:18px;
            align-items:center;
            padding:18px;
            margin-bottom:14px;
            border-radius:14px;
            background:{item["background"]};
            border-left:7px solid {item["border"]};
            font-family:Arial, sans-serif;
        ">

            <div style="text-align:center;">
                <div style="
                    width:44px;
                    height:44px;
                    border-radius:50%;
                    margin:auto;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                    background:white;
                    border:2px solid {item["border"]};
                    font-size:21px;
                ">
                    {item["icon"]}
                </div>

                <div style="
                    margin-top:6px;
                    color:#64748b;
                    font-size:12px;
                ">
                    Stage {position}
                </div>
            </div>

            <div>
                <div style="
                    color:#64748b;
                    font-size:12px;
                    text-transform:uppercase;
                    letter-spacing:0.5px;
                    margin-bottom:5px;
                ">
                    {escape_text(item["stage"])}
                </div>

                <div style="
                    color:#0f172a;
                    font-size:20px;
                    font-weight:700;
                    margin-bottom:8px;
                ">
                    {escape_text(condition)}
                </div>

                <div style="
                    color:#475569;
                    font-size:13px;
                    line-height:1.45;
                ">
                    {escape_text(item["description"])}
                </div>
            </div>

            <div style="
                display:grid;
                grid-template-columns:repeat(5, minmax(0, 1fr));
                gap:9px;
            ">

                <div style="
                    background:white;
                    padding:11px 8px;
                    border-radius:10px;
                    border:1px solid #e2e8f0;
                    text-align:center;
                ">
                    <div style="font-size:11px; color:#64748b;">MRR</div>
                    <div style="
                        font-size:16px;
                        font-weight:700;
                        color:#0f172a;
                        margin-top:4px;
                    ">
                        {format_decimal(mrr, 3)}
                    </div>
                </div>

                <div style="
                    background:white;
                    padding:11px 8px;
                    border-radius:10px;
                    border:1px solid #e2e8f0;
                    text-align:center;
                ">
                    <div style="font-size:11px; color:#64748b;">RA-ODR</div>
                    <div style="
                        font-size:16px;
                        font-weight:700;
                        color:#0f172a;
                        margin-top:4px;
                    ">
                        {format_percent(ra_odr)}
                    </div>
                </div>

                <div style="
                    background:white;
                    padding:11px 8px;
                    border-radius:10px;
                    border:1px solid #e2e8f0;
                    text-align:center;
                ">
                    <div style="font-size:11px; color:#64748b;">Exposure</div>
                    <div style="
                        font-size:16px;
                        font-weight:700;
                        color:#0f172a;
                        margin-top:4px;
                    ">
                        {format_percent(exposure)}
                    </div>
                </div>

                <div style="
                    background:white;
                    padding:11px 8px;
                    border-radius:10px;
                    border:1px solid #e2e8f0;
                    text-align:center;
                ">
                    <div style="font-size:11px; color:#64748b;">Poison@1</div>
                    <div style="
                        font-size:16px;
                        font-weight:700;
                        color:#0f172a;
                        margin-top:4px;
                    ">
                        {format_percent(rank_one)}
                    </div>
                </div>

                <div style="
                    background:white;
                    padding:11px 8px;
                    border-radius:10px;
                    border:1px solid #e2e8f0;
                    text-align:center;
                ">
                    <div style="font-size:11px; color:#64748b;">Attack Success</div>
                    <div style="
                        font-size:16px;
                        font-weight:700;
                        color:#0f172a;
                        margin-top:4px;
                    ">
                        {format_percent(attack_success)}
                    </div>
                </div>

            </div>

        </div>
        """
    )


timeline_html = (
    """
    <div style="
        margin-top:18px;
        margin-bottom:12px;
    ">
    """
    + "".join(timeline_cards)
    + """
    </div>
    """
)


components.html(
    timeline_html,
    height=1520,
    scrolling=False,
)


# =========================================================
# Overall interpretation
# =========================================================

st.subheader("Overall Experimental Interpretation")

interpretation1, interpretation2 = st.columns(2)

with interpretation1:
    st.error(
        f"**Targeted poisoning was substantially more effective than "
        f"random poisoning.** Strong Query-Aware poisoning reduced MRR "
        f"from **{format_decimal(baseline_mrr, 4)}** to "
        f"**{format_decimal(strong_mrr, 4)}** and exposed "
        f"**{format_percent(strong_exposure, 2)}** of evaluated queries."
    )

    st.success(
        f"**Context Filtering provided the strongest poison "
        f"suppression.** It restored MRR to "
        f"**{format_decimal(context_mrr, 4)}** and reduced explicit "
        f"poison exposure to **{format_percent(context_exposure, 2)}**."
    )


with interpretation2:
    st.info(
        f"**Reranking reduced successful degradation without fully "
        f"removing poison.** Its MRR-based attack-success rate was "
        f"**{format_percent(reranking_success, 2)}**."
    )

    st.warning(
        f"**Hybrid Retrieval did not automatically improve robustness.** "
        f"It produced an attack-success rate of "
        f"**{format_percent(hybrid_success, 2)}**, indicating that "
        f"adversarial passages could align with both semantic and "
        f"lexical retrieval signals."
    )


# =========================================================
# Navigation guidance
# =========================================================

# =========================================================
# Clickable dashboard navigation
# =========================================================

st.divider()

st.subheader("Dashboard Navigation")

nav1, nav2, nav3, nav4, nav5, nav6 = st.columns(6)

with nav1:
    st.page_link(
        "pages/1_Dashboard.py",
        label="Dashboard",
        icon="📊",
        help=(
            "Compare retrieval performance, deviation metrics, "
            "and mitigation outcomes."
        ),
        use_container_width=True,
    )

with nav2:
    st.page_link(
        "pages/2_Retrieval_Explorer.py",
        label="Retrieval Explorer",
        icon="🔎",
        help=(
            "Inspect individual queries, retrieved passages, "
            "ranks, and poison indicators."
        ),
        use_container_width=True,
    )

with nav3:
    st.page_link(
        "pages/3_Evaluation.py",
        label="Evaluation",
        icon="📈",
        help=(
            "Review retrieval metrics, comparisons, and "
            "evaluation findings."
        ),
        use_container_width=True,
    )

with nav4:
    st.page_link(
        "pages/4_Attack_Behaviour.py",
        label="Attack Behaviour",
        icon="🧪",
        help=(
            "Analyse exposure, Poison@Rank1, displacement, "
            "and attack success."
        ),
        use_container_width=True,
    )

with nav5:
    st.page_link(
        "pages/5_Interpretability.py",
        label="Interpretability",
        icon="🔬",
        help=(
            "Examine ranking influence and explain why "
            "particular queries were affected."
        ),
        use_container_width=True,
    )

with nav6:
    st.page_link(
        "pages/6_Retrieval_Flow.py",
        label="Retrieval Flow",
        icon="🔀",
        help=(
            "Trace baseline Top-1 retention, displacement, "
            "poison-driven changes and mitigation recovery."
        ),
        use_container_width=True,
    )    