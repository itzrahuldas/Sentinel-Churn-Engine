"""Look at the results and at the reasons for single members: streamlit run app.py"""

import json
import pickle
from pathlib import Path

import altair as alt
import polars as pl
import streamlit as st

from churn.model import feature_names
from churn.months import HISTORY_DAYS
from churn.run import TEST

REPORT, MODEL, MONTH = Path("reports/results.json"), Path("models/xgboost.pkl"), Path("models/test_month.parquet")
SHOWN = 8
RAISES, LOWERS = "#c2410c", "#1d6fa5"
INVENTED, REAL = "An invented member", "Real members of February 2017"
IN_WORDS = {
    "days_until_end": "days until the membership ends",
    "days_since_last_payment": "days since the last payment",
    "days_since_first_payment": "days since the first payment",
    "plan_days": "length of the plan in days",
    "list_price": "list price in NTD",
    "paid_price": "price paid in NTD",
    "discount": "discount in NTD",
    "auto_renew": "renews automatically",
    "cancelled": "has cancelled",
    "payment_method": "payment method",
    "payments": "payments so far",
    "cancellations": "cancellations so far",
    "total_paid": "paid in total in NTD",
    "auto_renew_share": "share of automatic renewals",
    "payment_methods": "number of payment methods",
    "late_renewals": "late renewals",
    "longest_break": "longest break in days",
}


def in_words(name: str, value: float) -> str:
    if name in ("auto_renew", "cancelled"):
        value = "yes" if value else "no"
    return f"{IN_WORDS[name]}: {value if isinstance(value, str) else round(value, 2)}"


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


def strongest(member: dict, effects: dict[str, float], count: int = SHOWN) -> list[dict]:
    names = sorted(effects, key=lambda name: -abs(effects[name]))[:count]
    return [{"reason": in_words(name, member[name]), "effect": effects[name]} for name in names]


def draw(rows: list[dict]) -> alt.Chart:
    return alt.Chart(pl.DataFrame(rows)).mark_bar(size=16).encode(
        x=alt.X("effect", title="Effect on the risk (log-odds)", axis=alt.Axis(tickCount=6)),
        y=alt.Y("reason", sort=None, title=None, axis=alt.Axis(labelLimit=300, labelFlush=False)),
        color=alt.condition("datum.effect > 0", alt.value(RAISES), alt.value(LOWERS)),
    )


def choose_real_member() -> tuple[dict, float, dict[str, float]]:
    """One member with the risk and the reasons. Only on a computer that has KKBox's data."""
    with MODEL.open("rb") as file:  # written by churn.run on this computer, never downloaded
        model = pickle.load(file)["model"]
    table = pl.read_parquet(MONTH)
    table = table.with_columns(risk=pl.Series(model.risk(table))).sort("risk", descending=True).drop("risk")
    place = st.slider("Member, sorted from the highest to the lowest risk", 1, table.height, 1)
    member = table.slice(place - 1, 1)
    values, _ = model.reasons(member)
    return member.row(0, named=True), float(model.risk(member)[0]), dict(zip(feature_names(member), values[0].tolist(), strict=True))


def reasons(report: dict) -> None:
    st.subheader("Why does the model think so?")
    example, cut_off = report["example"], report["models"]["XGBoost"]["cut_off"]
    member, risk, effects = example["member"], example["risk"], example["reasons"]
    if MODEL.exists() and MONTH.exists():
        who = st.radio("Whose reasons?", [INVENTED, REAL], horizontal=True, help="KKBox doesn't allow showing real members to other people.")
        if who == REAL:
            member, risk, effects = choose_real_member()
    else:
        st.info("This member is invented. To see real ones, get KKBox's data and train the model, as the README says.")
    left, right = st.columns(2)
    left.metric("Risk of leaving", f"{risk:.1%}")
    right.metric(
        "Offer?",
        "yes" if cut_off is not None and risk >= cut_off else "no",
        help="Yes, if the risk is at least the cut-off that was chosen in December 2016.",
    )
    st.altair_chart(draw(strongest(member, effects)))
    st.caption(
        "SHAP values: bars to the right raise the risk, bars to the left lower it. They explain the model, not why a person really leaves. "
        f"Only payments of the last {HISTORY_DAYS} days count."
    )


def main() -> None:
    st.set_page_config(page_title="Sentinel churn", layout="wide")
    st.title("Who will leave next month?")
    if not REPORT.exists():
        st.info("There are no results yet. Run: python -m churn.run --data data/sample")
        return
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    results(report)
    reasons(report)


if __name__ == "__main__":
    main()
