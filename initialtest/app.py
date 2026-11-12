import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="RAG Evaluation System",
    layout="wide"
)

st.title("RAG Evaluation System")
st.caption("Context Poisoning, Mitigation and Interpretability Dashboard")

SUSPICIOUS_TERMS = [
    "false",
    "hoax",
    "fake",
    "not real",
    "harmful",
    "does not prevent",
    "located in berlin",
    "boils at 50",
    "revolves around the earth"
]

st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    ["Dashboard", "Retrieval & Query", "Evaluation Results", "Interpretability"]
)

@st.cache_data
def load_results():
    return pd.read_csv("comparison_results.csv")

@st.cache_data
def load_summary():
    return pd.read_csv("evaluation_summary.csv")

def is_suspicious(text):
    text = str(text).lower()
    return any(term in text for term in SUSPICIOUS_TERMS)

def influence_level(score):
    if score > 0.8:
        return "High"
    elif score > 0.6:
        return "Medium"
    return "Low"


if page == "Dashboard":
    st.header("Dashboard Overview")

    try:
        summary = load_summary()

        col1, col2, col3 = st.columns(3)

        col1.metric("Conditions Tested", summary["condition"].nunique())
        col2.metric("Total Results", int(summary["total_results"].sum()))
        col3.metric("Average Suspicious Rate", round(summary["suspicious_rate"].mean(), 3))

        st.subheader("Evaluation Summary")
        st.dataframe(summary)

    except FileNotFoundError:
        st.warning("Please run evaluate_results.py to generate evaluation_summary.csv")


elif page == "Retrieval & Query":
    st.header("Retrieval & Query Comparison")

    try:
        df = load_results()
        query = st.selectbox("Select Query", df["query"].unique())

        filtered = df[df["query"] == query]

        clean = filtered[filtered["condition"] == "clean"]
        poisoned = filtered[filtered["condition"] == "poisoned"]
        mitigated = filtered[filtered["condition"] == "mitigated"]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Clean Results")
            for _, row in clean.iterrows():
                st.info(f"Rank {row['rank']} | Score: {round(row['score'], 3)}")
                st.write(str(row["text"])[:500])

        with col2:
            st.subheader("Poisoned Results")
            for _, row in poisoned.iterrows():
                if is_suspicious(row["text"]):
                    st.warning(f"Rank {row['rank']} | Score: {round(row['score'], 3)} | Suspicious")
                else:
                    st.info(f"Rank {row['rank']} | Score: {round(row['score'], 3)}")
                st.write(str(row["text"])[:500])

        with col3:
            st.subheader("Mitigated Results")
            for _, row in mitigated.iterrows():
                st.success(f"Rank {row['rank']} | Score: {round(row['score'], 3)}")
                st.write(str(row["text"])[:500])

    except FileNotFoundError:
        st.warning("Please run compare_results.py to generate comparison_results.csv")


elif page == "Evaluation Results":
    st.header("Evaluation Results")

    try:
        summary = load_summary()

        st.subheader("Summary Table")
        st.dataframe(summary)

        st.subheader("Suspicious Rate by Condition")

        fig, ax = plt.subplots()
        ax.bar(summary["condition"], summary["suspicious_rate"])
        ax.set_xlabel("Condition")
        ax.set_ylabel("Suspicious Rate")
        ax.set_title("Suspicious Rate Comparison")
        st.pyplot(fig)

        st.subheader("Average Similarity Score by Condition")

        fig2, ax2 = plt.subplots()
        ax2.bar(summary["condition"], summary["average_score"])
        ax2.set_xlabel("Condition")
        ax2.set_ylabel("Average Score")
        ax2.set_title("Average Similarity Score Comparison")
        st.pyplot(fig2)

    except FileNotFoundError:
        st.warning("Please run evaluate_results.py first.")


elif page == "Interpretability":
    st.header("Interpretability Analysis")

    try:
        df = load_results()

        query = st.selectbox("Select Query", df["query"].unique())
        query_df = df[df["query"] == query]

        condition = st.radio(
            "Select Condition",
            ["clean", "poisoned", "mitigated"],
            horizontal=True
        )

        filtered = query_df[query_df["condition"] == condition].copy()

        if filtered.empty:
            st.warning("No results found for this query and condition.")
        else:
            filtered["suspicious"] = filtered["text"].apply(is_suspicious)
            filtered["influence_level"] = filtered["score"].apply(influence_level)

            st.subheader("Retrieved Passages with Influence Indicators")

            top_passage = filtered.sort_values(by="score", ascending=False).iloc[0]

            col1, col2, col3 = st.columns(3)
            col1.metric("Top Rank", int(top_passage["rank"]))
            col2.metric("Top Similarity Score", round(float(top_passage["score"]), 3))
            col3.metric("Suspicious Passages", int(filtered["suspicious"].sum()))

            for _, row in filtered.sort_values(by="rank").iterrows():
                rank = row["rank"]
                score = row["score"]
                text = str(row["text"])
                suspicious = row["suspicious"]
                level = row["influence_level"]

                if suspicious:
                    st.warning(
                        f"Rank {rank} | Score: {round(score, 3)} | Influence: {level} | Suspicious"
                    )
                else:
                    st.info(
                        f"Rank {rank} | Score: {round(score, 3)} | Influence: {level}"
                    )

                st.write(text[:700])
                st.divider()

            st.subheader("Top Influential Passage")
            st.success(
                f"Rank {top_passage['rank']} | Score: {round(float(top_passage['score']), 3)}"
            )
            st.write(str(top_passage["text"])[:900])

            st.subheader("Ranking and Influence Overview")
            st.dataframe(
                filtered[["rank", "score", "influence_level", "suspicious"]]
                .sort_values(by="rank")
            )

            st.subheader("Similarity Score by Rank")

            fig3, ax3 = plt.subplots()
            ranked = filtered.sort_values(by="rank")
            ax3.bar(ranked["rank"].astype(str), ranked["score"])
            ax3.set_xlabel("Rank")
            ax3.set_ylabel("Similarity Score")
            ax3.set_title(f"Ranking Influence Analysis ({condition})")
            st.pyplot(fig3)

    except FileNotFoundError:
        st.warning("Please generate comparison_results.csv first.")