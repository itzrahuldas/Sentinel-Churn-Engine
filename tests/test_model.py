import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from churn.data import in_sample, unpack
from churn.model import Money, NobodyLeaves, SimpleRule, best_cut_off, feature_names, leavers_found, score
from churn.run import CHOOSE, TEST, TRAIN, markdown, run, train

MONEY = Money(offer=10, works=0.5, month=10, months=10)  # a leaver who is won back brings 50, so an offer pays off from 20 % risk


def test_months_are_in_order_and_january_is_left_out():
    """On 31 January nobody can know yet who left in January."""
    assert [*TRAIN, CHOOSE, *TEST] == sorted([*TRAIN, CHOOSE, *TEST]) and "2017-01" not in [*TRAIN, CHOOSE, *TEST]


def test_the_cut_off_earns_the_most():
    churn, risk = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0]), np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1])
    best = best_cut_off(churn, risk, MONEY)
    assert best == 0.7
    assert max(MONEY.gain(churn, risk >= other) for other in risk) == MONEY.gain(churn, risk >= best) == 70


def test_members_with_the_same_risk_are_treated_the_same():
    churn, risk = np.array([1, 0, 0, 0, 0, 0, 0, 0]), np.full(8, 0.1)
    assert best_cut_off(churn, risk, MONEY) == float("inf")  # picking only the leaver would be cheating


def test_a_month_without_leavers_has_no_recall():
    found = score(np.array([0, 0]), np.array([0.9, 0.2]), 0.5, MONEY)
    assert found["recall"] is None and found["gain_per_1000"] == -5000


def test_leavers_found_with_a_fixed_number_of_offers():
    assert leavers_found(np.array([1, 0, 1, 1]), np.array([0.1, 0.9, 0.8, 0.3]), 3) == 2


def test_scores_by_hand():
    found = score(np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), 0.5, MONEY)
    assert (found["precision"], found["recall"], found["offers_per_1000"], found["auc"]) == (0.5, 0.5, 500, 0.75)
    assert found["gain_per_1000"] == (50 - 2 * 10) / 4 * 1000


def test_nobody_leaves_sends_no_offers_even_if_everybody_leaves():
    churn = np.ones(10)
    assert best_cut_off(churn, NobodyLeaves().risk(pl.DataFrame({"churn": churn})), MONEY) == float("inf")


def test_nobody_leaves_sends_no_offers():
    table = pl.DataFrame({"churn": [1, 0]})
    found = score(np.array([1, 0]), NobodyLeaves().risk(table), float("inf"), MONEY)
    assert found["precision"] is None and (found["auc"], found["recall"], found["gain_per_1000"]) == (0.5, 0, 0)


def test_the_simple_rule():
    table = pl.DataFrame({"cancelled": [1, 0, 0], "auto_renew": [1, 0, 1]})
    assert SimpleRule().risk(table).tolist() == [1, 1, 0]


@pytest.fixture(scope="module")
def models(tables):
    return train(tables[0])


def test_the_models_find_the_pattern_in_the_invented_data(models, tables):
    """In the invented data, members without automatic renewal leave much more often."""
    table = tables[0][TEST[0]]
    for name in ("Logistic regression", "XGBoost"):
        assert score(table["churn"].to_numpy(), models[name].risk(table), 0.5, MONEY)["auc"] > 0.65


def test_the_reasons_add_up_to_the_prediction(models, tables):
    table = tables[0][TEST[0]].head(50)
    values, start = models["XGBoost"].reasons(table)
    assert values.shape == (50, len(feature_names(table)))
    assert 1 / (1 + np.exp(-(values.sum(axis=1) + start))) == pytest.approx(models["XGBoost"].risk(table), abs=1e-5)


def test_the_features_hold_no_label_and_nothing_personal(tables):
    """Age, gender and city would also come from a file that was written after the test months."""
    hidden = {"churn", "churn_by_rule", "msno", "month", "age", "bd", "gender", "city"}
    assert not any(hidden & set(feature_names(table)) for table in tables[0].values())


def test_a_new_category_does_not_stop_a_model(models, tables):
    table = tables[0][TEST[0]].head(5).with_columns(payment_method=pl.lit(999, dtype=pl.Int32))
    assert all(len(model.risk(table)) == 5 for model in models.values())


def test_the_sample_keeps_the_same_people_in_every_file(raw):
    def people(name, share):
        return set(pl.read_csv(raw / name, columns=["msno"]).filter(in_sample(share))["msno"])

    assert 0.2 < len(people("transactions.csv", 0.3)) / len(people("transactions.csv", 1)) < 0.4
    assert people("train.csv", 0.3) == people("train.csv", 1) & people("transactions.csv", 0.3)


def test_a_missing_file_is_named(tmp_path):
    with pytest.raises(SystemExit, match="transactions.csv.7z is missing"):
        unpack(tmp_path)


def test_packed_files_are_unpacked(raw, tmp_path):
    import py7zr

    for path in raw.glob("*.csv"):
        with py7zr.SevenZipFile(tmp_path / f"{path.name}.7z", "w") as archive:
            archive.write(path, path.name)
    unpack(tmp_path)
    assert all((tmp_path / path.name).read_bytes() == path.read_bytes() for path in raw.glob("*.csv"))


def test_the_whole_run(sample):
    report, _, _ = run(sample, Money())
    text = markdown(json.loads(json.dumps(report)))
    assert text.count("| XGBoost |") == 3 and "none sent" in text
    assert report["models"]["Nobody leaves"]["2017-02"]["gain_per_1000"] == 0
    assert set(report["gain_if_offers_work_for"]) == {"0.1", "0.2", "0.3"}
    for month, found in report["same_number_of_offers"].items():
        rule, people = report["models"]["Simple rule"][month], report["months"][month]
        assert found["offers"] == round(rule["offers_per_1000"] * people["members"] / 1000)
        assert found["Simple rule"] == round(rule["recall"] * people["churn"] * people["members"])
    for result in report["models"].values():
        assert all(result[month]["gain_with_hindsight_per_1000"] >= result[month]["gain_per_1000"] for month in TEST)
    example = report["example"]
    assert 1 / (1 + np.exp(-(example["start"] + sum(example["reasons"].values())))) == pytest.approx(example["risk"], abs=1e-5)


def test_the_readme_shows_the_saved_results():
    root = Path(__file__).parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    report = json.loads((root / "reports" / "results.json").read_text(encoding="utf-8"))
    rows = [line for line in markdown(report).splitlines() if line.startswith("|")]
    assert len(rows) == 17 and not [row for row in rows if row not in readme]
    start = readme.split("\n## ")[0]
    assert "\n".join(rows[:5]) in start and "assets/app.png" in start
    gains = {month: {name: result[month]["gain_per_1000"] for name, result in report["models"].items()} for month in TEST}
    assert [max(gain, key=gain.get) for gain in gains.values()] == ["XGBoost", "Simple rule"]
    assert "In February XGBoost would have earned the most, in March the simple rule." in start
    left = {month: f"{report['months'][month]['churn']:.1%}" for month in TEST}
    expected = {month: f"{report['models']['XGBoost'][month]['expected_churn']:.1%}" for month in TEST}
    assert f"It expected {expected['2017-03']} to leave in March, and {left['2017-03']} left" in start
    assert f"In February the gap was smaller: {expected['2017-02']} against {left['2017-02']}" in start
    assert f"By that rule, {report['checks']['2017-03']['churn_by_rule']:.1%} left in March" in start
    assert f"a risk of {report['example']['risk']:.1%}" in start
    for month in TEST:
        found = report["same_number_of_offers"][month]
        assert f"| {found['offers']:,} | {found['Simple rule']:,} | {found['Logistic regression']:,} | {found['XGBoost']:,} |" in readme
    hindsight = [f"{report['models'][name]['2017-03']['gain_with_hindsight_per_1000']:,.0f}" for name in ("Logistic regression", "XGBoost")]
    assert f"{hindsight[0]} and {hindsight[1]} NTD" in readme
    for month in TEST:
        assert f"{report['months'][month]['members']:,} members, {report['months'][month]['churn']:.1%} left" in readme
    for name in ("Simple rule", "Logistic regression", "XGBoost"):
        gains = [f"{report['models'][name][month]['gain_by_rule_per_1000']:,.0f} NTD" for month in TEST]
        assert f"| {name} | {gains[0]} | {gains[1]} |" in readme
