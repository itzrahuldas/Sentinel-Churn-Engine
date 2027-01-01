"""Train on older months, choose the cut-off on a later one, test on the months after that.

    python -m churn.run --data data/sample

The order copies real life. On 31 January 2017 the company wants to know who leaves in February. Who left in
January is not known yet, because that takes 30 days to find out. So January is left out, December chooses the
cut-off, and the three months before December train the models.
"""

import argparse
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from churn.model import MODELS, Money, auc_lead, best_cut_off, feature_names, score
from churn.months import features, month_start, month_table

TRAIN = ("2016-09", "2016-10", "2016-11")
CHOOSE = "2016-12"
TEST = ("2017-02", "2017-03")
NOT_OVER = "2017-03"  # the data ends on 31 March, so only KKBox's own labels tell who left in this month


def kkbox_labels(labels: pl.DataFrame, month: str) -> pl.DataFrame:
    return labels.filter(pl.col("month") == month_start(month)).select("msno", churn=pl.col("is_churn"))


def build_tables(folder: Path) -> tuple[dict[str, pl.DataFrame], dict[str, float]]:
    payments, members, labels = (pl.read_parquet(folder / f"{name}.parquet") for name in ("payments", "members", "labels"))
    tables = {month: month_table(payments, members, month_start(month)) for month in (*TRAIN, CHOOSE, TEST[0])}
    asked = features(payments, members, month_start(NOT_OVER))
    tables[NOT_OVER] = asked.join(kkbox_labels(labels, NOT_OVER), on="msno").with_columns(month=pl.lit(month_start(NOT_OVER)))

    both = tables[TEST[0]].join(kkbox_labels(labels, TEST[0]), on="msno", suffix="_kkbox")
    checks = {
        "members_with_both_labels": both.height,
        "labels_agree": both.select((pl.col("churn") == pl.col("churn_kkbox")).mean()).item(),
        "without_label_in_march": asked.height - tables[NOT_OVER].height,
    }
    return tables, checks


def train(tables: dict[str, pl.DataFrame]) -> dict:
    older = pl.concat([tables[month] for month in TRAIN])
    return {name: kind().fit(older, tables[CHOOSE]) for name, kind in MODELS.items()}


def evaluate(models: dict, tables: dict[str, pl.DataFrame], money: Money) -> dict:
    """Choose each model's cut-off in one month and use it unchanged in the test months."""
    churn = {month: tables[month]["churn"].to_numpy() for month in (CHOOSE, *TEST)}
    results = {}
    for name, model in models.items():
        cut_off = best_cut_off(churn[CHOOSE], model.risk(tables[CHOOSE]), money)
        results[name] = {"cut_off": cut_off if np.isfinite(cut_off) else None}
        for month in TEST:
            results[name][month] = score(churn[month], model.risk(tables[month]), cut_off, money)
    return results


def importance(model, table: pl.DataFrame) -> dict[str, float]:
    values, _ = model.reasons(table)
    sizes = dict(zip(feature_names(table), np.abs(values).mean(axis=0).tolist(), strict=True))
    return dict(sorted(sizes.items(), key=lambda item: -item[1]))


def markdown(report: dict) -> str:
    def percent(value: float | None) -> str:
        return "none sent" if value is None else f"{value:.0%}"

    lines = []
    for month in TEST:
        facts = report["months"][month]
        lines += [
            f"{month}: {facts['members']:,} members, {facts['churn']:.1%} left",
            "",
            "| | AUC | Precision | Recall | Offers per 1,000 members | Profit per 1,000 members |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, result in report["models"].items():
            row = result[month]
            lines.append(
                f"| {name} | {row['auc']:.3f} | {percent(row['precision'])} | {percent(row['recall'])} "
                f"| {row['offers_per_1000']:.0f} | {row['profit_per_1000']:,.0f} NTD |"
            )
        low, high = report["auc_lead"][month]
        lines += ["", f"AUC lead of XGBoost over logistic regression: {low:+.3f} to {high:+.3f} (95 % interval)", ""]
    return "\n".join(lines)


def run(folder: Path, money: Money) -> tuple[dict, dict, dict[str, pl.DataFrame]]:
    tables, checks = build_tables(folder)
    models = train(tables)
    lead = {}
    for month in TEST:
        churn = tables[month]["churn"].to_numpy()
        lead[month] = auc_lead(churn, models["XGBoost"].risk(tables[month]), models["Logistic regression"].risk(tables[month]))
    other_money = {}
    for works in (0.1, 0.2, 0.3):
        varied = Money(**asdict(money) | {"works": works})
        other_money[str(works)] = {name: result[TEST[0]]["profit_per_1000"] for name, result in evaluate(models, tables, varied).items()}
    report = {
        "months": {month: {"members": table.height, "churn": table["churn"].mean()} for month, table in tables.items()},
        "checks": checks,
        "money": asdict(money),
        "models": evaluate(models, tables, money),
        "auc_lead": lead,
        "profit_if_offers_work_for": other_money,
        "importance": importance(models["XGBoost"], tables[TEST[0]]),
    }
    return report, models, tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/sample"))
    parser.add_argument("--report", type=Path, default=Path("reports/results.json"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    options = parser.parse_args()
    report, models, tables = run(options.data, Money())
    options.report.parent.mkdir(parents=True, exist_ok=True)
    options.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    options.models.mkdir(parents=True, exist_ok=True)
    with (options.models / "xgboost.pkl").open("wb") as file:
        pickle.dump({"model": models["XGBoost"], "cut_off": report["models"]["XGBoost"]["cut_off"]}, file)
    tables[TEST[0]].write_parquet(options.models / "test_month.parquet")
    print(markdown(report))
    print(f"KKBox's own labels agree with mine for {report['checks']['labels_agree']:.1%} of the members in {TEST[0]}.")


if __name__ == "__main__":
    main()
