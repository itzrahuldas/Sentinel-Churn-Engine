"""Train on older months, choose the cut-off on a later one, test on the months after that.

    python -m churn.run --data data/sample

The order copies real life. On 31 January 2017 the company wants to know who leaves in February. Who left in
January is not known yet, because that takes 30 days to find out. So January is left out, December only chooses
the cut-off, and the three months before December train the models.
"""

import argparse
import json
import pickle
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from churn.model import MODELS, Money, auc_lead, best_cut_off, feature_names, leavers_found, score
from churn.months import left, month_start, month_table

TRAIN = ("2016-09", "2016-10", "2016-11")
CHOOSE = "2016-12"
TEST = ("2017-02", "2017-03")  # scored with KKBox's own labels
INVENTED_MEMBER = {
    "days_until_end": 10, "days_since_last_payment": 20, "days_since_first_payment": 180, "plan_days": 30, "list_price": 149,
    "paid_price": 149, "discount": 0, "auto_renew": 0, "cancelled": 0, "payment_method": 38, "payments": 6, "cancellations": 0,
    "total_paid": 894, "auto_renew_share": 0.0, "payment_methods": 1, "late_renewals": 2, "longest_break": 5,
}  # fmt: skip


def kkbox_labels(labels: pl.DataFrame, month: str) -> pl.DataFrame:
    return labels.filter(pl.col("month") == month_start(month)).select("msno", churn=pl.col("is_churn"))


def build_tables(folder: Path) -> tuple[dict[str, pl.DataFrame], dict[str, dict]]:
    """The tables of all months, and how well my choice of members and my labels fit KKBox's."""
    payments, labels = (pl.read_parquet(folder / f"{name}.parquet") for name in ("payments", "labels"))
    tables, checks = {}, {}
    for month in (*TRAIN, CHOOSE):
        tables[month] = month_table(payments, left(payments, month_start(month)), month_start(month))
    for month in TEST:
        start, theirs = month_start(month), kkbox_labels(labels, month)
        by_rule = left(payments, start).rename({"churn": "churn_by_rule"})
        tables[month] = month_table(payments, theirs, start).join(by_rule, on="msno", validate="1:1")
        leavers = tables[month].filter(pl.col("churn") == 1)
        only_theirs = theirs.join(tables[month], on="msno", how="anti")
        asked = by_rule.height
        checks[month] = {
            "asked": asked,
            "without_their_label": asked - tables[month].height,
            "only_in_their_list": only_theirs.height,
            "churn_only_in_their_list": only_theirs["churn"].mean(),
            "churn_by_rule": tables[month]["churn_by_rule"].mean(),
            "their_leavers_who_left_by_rule": leavers["churn_by_rule"].mean(),
        }
    return tables, checks


def train(tables: dict[str, pl.DataFrame]) -> dict:
    older = pl.concat([tables[month] for month in TRAIN])
    return {name: kind().fit(older) for name, kind in MODELS.items()}


def evaluate(models: dict, tables: dict[str, pl.DataFrame], money: Money) -> dict:
    """Choose each model's cut-off in one month and use it unchanged in the test months."""
    churn = {month: tables[month]["churn"].to_numpy() for month in (CHOOSE, *TEST)}
    results = {}
    for name, model in models.items():
        cut_off = best_cut_off(churn[CHOOSE], model.risk(tables[CHOOSE]), money)
        results[name] = {"cut_off": cut_off if np.isfinite(cut_off) else None}
        for month in TEST:
            risk = model.risk(tables[month])
            by_rule = score(tables[month]["churn_by_rule"].to_numpy(), risk, cut_off, money)
            results[name][month] = score(churn[month], risk, cut_off, money)
            results[name][month] |= {"auc_by_rule": by_rule["auc"], "gain_by_rule_per_1000": by_rule["gain_per_1000"]}
    return results


def explain_example(model, table: pl.DataFrame) -> dict:
    """The reasons for one invented member, because the data of real ones may not be shown."""
    row = pl.DataFrame([INVENTED_MEMBER]).select(feature_names(table))
    values, start = model.reasons(row)
    reasons = dict(zip(row.columns, values[0].tolist(), strict=True))
    return {
        "member": INVENTED_MEMBER,
        "risk": float(model.risk(row)[0]),
        "start": float(start[0]),
        "reasons": dict(sorted(reasons.items(), key=lambda item: -abs(item[1]))),
    }


def importance(model, table: pl.DataFrame) -> dict[str, float]:
    values, _ = model.reasons(table)
    sizes = dict(zip(feature_names(table), np.abs(values).mean(axis=0).tolist(), strict=True))
    return dict(sorted(sizes.items(), key=lambda item: -item[1]))


def overview(report: dict) -> list[str]:
    """Both test months in one short table."""
    lines = ["| | AUC, February | AUC, March | Gain, February | Gain, March |", "|---|---:|---:|---:|---:|"]
    for name in ("Simple rule", "Logistic regression", "XGBoost"):
        first, second = (report["models"][name][month] for month in TEST)
        gains = f"{first['gain_per_1000']:,.0f} NTD | {second['gain_per_1000']:,.0f} NTD"
        lines.append(f"| {name} | {first['auc']:.3f} | {second['auc']:.3f} | {gains} |")
    return lines


def markdown(report: dict) -> str:
    def percent(value: float | None) -> str:
        return "none sent" if value is None else f"{value:.0%}"

    lines = [*overview(report), ""]
    for month in TEST:
        facts = report["months"][month]
        lines += [
            f"{month}: {facts['members']:,} members, {facts['churn']:.1%} left",
            "",
            "| | AUC | Precision | Recall | Offers per 1,000 members | Gain per 1,000 members |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, result in report["models"].items():
            row = result[month]
            lines.append(
                f"| {name} | {row['auc']:.3f} | {percent(row['precision'])} | {percent(row['recall'])} "
                f"| {row['offers_per_1000']:.0f} | {row['gain_per_1000']:,.0f} NTD |"
            )
        low, high = report["auc_lead"][month]
        lines += ["", f"AUC lead of XGBoost over logistic regression: {low:+.3f} to {high:+.3f} (95 % interval)"]
        found = report["same_number_of_offers"][month]
        lines.append(f"If all send {found['offers']:,} offers, like the simple rule, they find these leavers: " + ", ".join(
            f"{name} {found[name]:,}" for name in ("Simple rule", "Logistic regression", "XGBoost")
        ))  # fmt: skip
        check = report["checks"][month]
        lines += [
            f"Left by KKBox's list: {facts['churn']:.1%}. By KKBox's published rule, which the training uses: {check['churn_by_rule']:.1%}. "
            f"XGBoost expected {report['models']['XGBoost'][month]['expected_churn']:.1%}.",
            f"Of the members who left by the list, {check['their_leavers_who_left_by_rule']:.0%} also left by the rule.",
        ]
        other_gains = {
            "by the published rule": "gain_by_rule_per_1000",
            "with the best cut-off, known only afterwards": "gain_with_hindsight_per_1000",
        }
        for title, key in other_gains.items():
            lines.append(f"Gain {title}: " + ", ".join(f"{name} {result[month][key]:,.0f}" for name, result in report["models"].items()))
        lines.append("")
    example = report["example"]
    lines += [f"An invented member: risk {example['risk']:.0%}. The five strongest reasons (SHAP, change of the log-odds):", ""]
    lines += [f"- {name} = {example['member'][name]}: {value:+.2f}" for name, value in list(example["reasons"].items())[:5]]
    lines.append("")
    return "\n".join(lines)


def run(folder: Path, money: Money) -> tuple[dict, dict, dict[str, pl.DataFrame]]:
    tables, checks = build_tables(folder)
    models = train(tables)
    lead, found = {}, {}
    for month in TEST:
        churn = tables[month]["churn"].to_numpy()
        risks = {name: models[name].risk(tables[month]) for name in ("Simple rule", "Logistic regression", "XGBoost")}
        lead[month] = auc_lead(churn, risks["XGBoost"], risks["Logistic regression"])
        offers = int(risks["Simple rule"].sum())  # its risk is 1 for everyone who gets an offer, and 0 for all others
        found[month] = {"offers": offers} | {name: leavers_found(churn, risk, offers) for name, risk in risks.items()}
    other_money = {}
    for works in (0.1, 0.2, 0.3):
        varied = Money(**asdict(money) | {"works": works})
        other_money[str(works)] = {name: result[TEST[0]]["gain_per_1000"] for name, result in evaluate(models, tables, varied).items()}
    report = {
        "months": {month: {"members": table.height, "churn": table["churn"].mean()} for month, table in tables.items()},
        "checks": checks,
        "money": asdict(money),
        "models": evaluate(models, tables, money),
        "auc_lead": lead,
        "same_number_of_offers": found,
        "gain_if_offers_work_for": other_money,
        "importance": importance(models["XGBoost"], tables[TEST[0]]),
        "example": explain_example(models["XGBoost"], tables[TEST[0]]),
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
    for month, check in report["checks"].items():
        print(f"{month}: I ask about {check['asked']:,} members. {check['without_their_label']:,} of them have no label from KKBox and are left out.")
        extra, gone = check["only_in_their_list"], check["churn_only_in_their_list"]
        print(f"         KKBox labelled {extra:,} members that I don't ask about. {gone:.1%} of them left.")


if __name__ == "__main__":
    main()
