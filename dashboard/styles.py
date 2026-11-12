CONDITION_COLORS = {
    "Baseline": "#1f77b4",
    "Random Poisoning": "#7f7f7f",
    "Weak Query-Aware": "#f2c94c",
    "Strong Query-Aware": "#d62728",
    "Context Filtering": "#2ca02c",
    "Reranking": "#ff7f0e",
    "Hybrid Retrieval": "#9467bd",
}

CONDITION_EMOJIS = {
    "Baseline": "🟦",
    "Random Poisoning": "⬜",
    "Weak Query-Aware": "🟨",
    "Strong Query-Aware": "🟥",
    "Context Filtering": "🟩",
    "Reranking": "🟧",
    "Hybrid Retrieval": "🟪",
}


def apply_global_styles():
    return """
    <style>
        .main {
            background-color: #f8fafc;
        }

        .block-container {
            max-width: 1400px;
            padding-top: 3rem;
            padding-left: 3rem;
            padding-right: 3rem;
        }

        /* =================================================
           GLOBAL HIGH-CONTRAST TEXT
           ================================================= */

        h1, h2, h3, h4, h5, h6 {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        .stApp p,
        .stApp label,
        .stApp small,
        .stApp li,
        .stApp span {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] span,
        [data-testid="stMarkdownContainer"] li {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        /* Force captions and muted text to true black */
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] *,
        [data-testid="stCaptionContainer"] p,
        [data-testid="stCaptionContainer"] span,
        .stCaptionContainer,
        .stCaptionContainer * {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        /* Sidebar/navigation text */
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

        /* Tabs */
        button[data-baseweb="tab"],
        button[data-baseweb="tab"] p,
        button[data-baseweb="tab"] span,
        [data-baseweb="tab-list"] p,
        [data-baseweb="tab-list"] span {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        /* Expanders */
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] p,
        [data-testid="stExpander"] span {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        /* Metrics */
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricLabel"] span,
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div,
        [data-testid="stMetricDelta"],
        [data-testid="stMetricDelta"] * {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        /* Inputs/selects */
        [data-baseweb="select"] *,
        [data-baseweb="input"] *,
        input,
        textarea {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        /* Streamlit tables */
        [data-testid="stTable"],
        [data-testid="stTable"] *,
        .stTable,
        .stTable *,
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

        /* Best-effort dataframe styling */
        [data-testid="stDataFrame"],
        [data-testid="stDataFrame"] div,
        [data-testid="stDataFrame"] span {
            color: #000000 !important;
            opacity: 1 !important;
            -webkit-text-fill-color: #000000 !important;
        }

        /* =================================================
           EXISTING CUSTOM COMPONENTS
           ================================================= */

        .metric-card {
            padding: 18px;
            border-radius: 14px;
            background: white;
            border: 1px solid #e5e7eb;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
            margin-bottom: 12px;
        }

        .metric-label {
            font-size: 14px;
            color: #000000 !important;
            margin-bottom: 4px;
        }

        .metric-value {
            font-size: 28px;
            font-weight: 700;
            color: #000000 !important;
        }

        .poison-box {
            border-left: 6px solid #d62728;
            background: #fff1f2;
            padding: 12px;
            border-radius: 10px;
            margin-bottom: 10px;
        }

        .clean-box {
            border-left: 6px solid #2ca02c;
            background: #f0fdf4;
            padding: 12px;
            border-radius: 10px;
            margin-bottom: 10px;
        }

        .condition-header {
            padding: 10px 14px;
            border-radius: 10px;
            color: white !important;
            font-weight: 700;
            margin-bottom: 10px;
            text-align: center;
        }
    </style>
    """