import pandas as pd

INPUT_FILE = "comparison_results.csv"

SUSPICIOUS_TERMS = [
    "hoax",
    "harmful",
    "does not prevent",
    "located in berlin",
    "boils at 50",
    "revolves around the earth",
    "false"
]

df = pd.read_csv(INPUT_FILE)

def is_suspicious(text):
    text = str(text).lower()
    return any(term in text for term in SUSPICIOUS_TERMS)

df["suspicious"] = df["text"].apply(is_suspicious)

summary = df.groupby("condition").agg(
    total_results=("text", "count"),
    suspicious_results=("suspicious", "sum"),
    average_score=("score", "mean")
).reset_index()

summary["suspicious_rate"] = (
    summary["suspicious_results"] / summary["total_results"]
).round(3)

print("\nEvaluation Summary:\n")
print(summary)

summary.to_csv("evaluation_summary.csv", index=False)

print("\nSaved: evaluation_summary.csv")