import json
import pickle
from pathlib import Path

from streamlit.testing.v1 import AppTest

from churn.model import Money
from churn.run import TEST, run

APP = str(Path(__file__).parents[1] / "app.py")


def test_without_a_model_the_app_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "churn.run" in AppTest.from_file(APP, default_timeout=30).run().info[0].value


def test_the_app_shows_results_and_reasons(sample, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    report, models, tables = run(sample, Money())
    for folder in ("reports", "models"):
        (tmp_path / folder).mkdir()
    (tmp_path / "reports" / "results.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "models" / "xgboost.pkl").write_bytes(pickle.dumps({"model": models["XGBoost"], "cut_off": 0.0}))
    tables[TEST[0]].write_parquet(tmp_path / "models" / "test_month.parquet")
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and len(app.dataframe[0].value) == 4
    first = float(app.metric[0].value.rstrip("%"))
    app.slider[0].set_value(tables[TEST[0]].height).run()
    assert not app.exception and float(app.metric[0].value.rstrip("%")) < first
    assert app.metric[1].value == "yes"


def test_no_member_id_is_shown():
    assert "msno" not in Path(APP).read_text(encoding="utf-8")
