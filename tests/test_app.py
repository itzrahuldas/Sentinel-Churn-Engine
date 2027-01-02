import json
import pickle
import shutil
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import IN_WORDS, INVENTED, LOWERS, RAISES, REAL, draw, in_words, strongest
from churn.model import Money, feature_names
from churn.run import TEST, run

ROOT = Path(__file__).parents[1]
APP = str(ROOT / "app.py")


def test_without_a_report_the_app_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "churn.run" in AppTest.from_file(APP, default_timeout=30).run().info[0].value


def test_a_fresh_clone_shows_the_results_and_the_invented_member(tmp_path, monkeypatch):
    """The repo holds the report, but neither the model nor any data."""
    (tmp_path / "reports").mkdir()
    shutil.copy(ROOT / "reports" / "results.json", tmp_path / "reports")
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and len(app.dataframe[0].value) == 4
    assert app.metric[0].value == "9.7%" and app.metric[1].value == "no"
    assert len(app.radio) == 1 and "train the model" in app.info[0].value


def test_the_app_shows_results_and_reasons(sample, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report, models, tables = run(sample, Money())
    for folder in ("reports", "models"):
        (tmp_path / folder).mkdir()
    report["models"]["XGBoost"]["cut_off"] = 0.0
    (tmp_path / "reports" / "results.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "models" / "xgboost.pkl").write_bytes(pickle.dumps({"model": models["XGBoost"], "cut_off": 0.0}))
    tables[TEST[0]].write_parquet(tmp_path / "models" / "test_month.parquet")
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and len(app.dataframe[0].value) == 4
    who = app.radio[1]
    assert who.value == INVENTED and app.metric[0].value == f"{report['example']['risk']:.1%}" and not app.slider
    who.set_value(REAL).run()
    first = float(app.metric[0].value.rstrip("%"))
    app.slider[0].set_value(tables[TEST[0]].height).run()
    assert not app.exception and float(app.metric[0].value.rstrip("%")) < first
    assert app.metric[1].value == "yes"


def test_every_reason_has_its_own_plain_words(tables):
    assert set(IN_WORDS) == set(feature_names(tables[0][TEST[0]])) and len(set(IN_WORDS.values())) == len(IN_WORDS)
    assert in_words("auto_renew", 0) == "renews automatically: no" and in_words("cancelled", 1) == "has cancelled: yes"
    assert in_words("auto_renew_share", 1 / 3) == "share of automatic renewals: 0.33"


def test_the_chart_shows_the_strongest_reasons_with_their_direction():
    member, effects = {"payments": 6, "auto_renew": 0, "discount": 0}, {"payments": -0.2, "auto_renew": 1.0, "discount": 0.01}
    rows = strongest(member, effects, 2)
    assert rows == [{"reason": "renews automatically: no", "effect": 1.0}, {"reason": "payments so far: 6", "effect": -0.2}]
    color = draw(rows).to_dict()["encoding"]["color"]
    assert color["condition"] == {"test": "datum.effect > 0", "value": RAISES} and color["value"] == LOWERS


def test_no_member_id_is_shown():
    assert "msno" not in Path(APP).read_text(encoding="utf-8")
