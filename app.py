"""Look at the results and at the reasons for single members: streamlit run app.py"""

import json
import pickle
from pathlib import Path

import polars as pl
import streamlit as st

from churn.model import feature_names
from churn.run import TEST

REPORT, MODEL, MONTH = Path("reports/results.json"), Path("models/xgboost.pkl"), Path("models/test_month.parquet")
SHOWN = 8


def results(report: dict) -> None:
    st.subheader("How good are the models?")
    month = st.radio("Test month", TEST, horizontal=True)
    facts = report["months"][month]
    st.caption(f"{facts['members']:,} members whose membership ended in this month. {facts['churn']:.1%} left.")
    rows = [{"Model": name} | result[month] for name, result in report["models"].items()]
    st.dataframe(
        pl.DataFrame(rows).select(
            "Model",
            pl.col("auc").round(3).alias("AUC"),
            pl.col("precision").round(2).alias("Precision"),
            pl.col("recall").round(2).alias("Recall"),
            pl.col("offers_per_1000").round(0).alias("Offers per 1,000"),
            pl.col("gain_per_1000").round(0).alias("Gain per 1,000 (NTD)"),
        ),
        hide_index=True,
    )


def reasons(saved: dict, table: pl.DataFrame) -> None:
    st.subheader("Why does the model think so?")
    model, cut_off = saved["model"], saved["cut_off"]
    table = table.with_columns(risk=pl.Series(model.risk(table))).sort("risk", descending=True)
    place = st.slider("Member, sorted from the highest to the lowest risk", 1, table.height, 1)
    member = table.slice(place - 1, 1)
    risk = member["risk"].item()
    offer = cut_off is not None and risk >= cut_off
    left, right = st.columns(2)
    left.metric("Risk of leaving", f"{risk:.1%}")
    right.metric("Offer?", "yes" if offer else "no", help="Yes, if the risk is at least the cut-off that was chosen in December 2016.")

    plain = member.drop("risk")
    values, _ = model.reasons(plain)
    rows = [
        {"reason": f"{name} = {plain[name].item()}", "effect": float(value)}
        for name, value in zip(feature_names(plain), values[0], strict=True)
    ]
    rows.sort(key=lambda row: -abs(row["effect"]))
    st.bar_chart(pl.DataFrame(rows[:SHOWN]), x="reason", y="effect", horizontal=True, sort=False)
    st.caption("SHAP values: to the right raises the risk, to the left lowers it. They explain the model, not why a person really leaves.")


def main() -> None:
    st.set_page_config(page_title="Sentinel churn", layout="wide")
    st.title("Who will leave next month?")
    if not (REPORT.exists() and MODEL.exists() and MONTH.exists()):
        st.info("There is no trained model yet. Run: python -m churn.run --data data/sample")
        return
    results(json.loads(REPORT.read_text(encoding="utf-8")))
    with MODEL.open("rb") as file:  # written by churn.run on this computer, never downloaded
        saved = pickle.load(file)
    reasons(saved, pl.read_parquet(MONTH))


if __name__ == "__main__":
    main()
