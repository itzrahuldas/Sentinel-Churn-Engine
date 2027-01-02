"""The four ways to decide who will leave, and how good their decisions are."""

from dataclasses import dataclass

import numpy as np
import polars as pl
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.months import CATEGORIES

NOT_FEATURES = ("msno", "month", "churn", "churn_by_rule")
SEED = 7


def feature_names(table: pl.DataFrame) -> list[str]:
    return [name for name in table.columns if name not in NOT_FEATURES]


class NobodyLeaves:
    """The answer that is right most of the time and helps nobody."""

    def fit(self, train: pl.DataFrame) -> "NobodyLeaves":
        return self

    def risk(self, table: pl.DataFrame) -> np.ndarray:
        return np.zeros(table.height)


class SimpleRule:
    """Who cancelled or doesn't renew automatically will leave. Anyone could do this without a model."""

    def fit(self, train: pl.DataFrame) -> "SimpleRule":
        return self

    def risk(self, table: pl.DataFrame) -> np.ndarray:
        return table.select(((pl.col("cancelled") == 1) | (pl.col("auto_renew") == 0)).cast(pl.Float64)).to_series().to_numpy()


class Logistic:
    def fit(self, train: pl.DataFrame) -> "Logistic":
        numbers = [name for name in feature_names(train) if name not in CATEGORIES]
        prepare = make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numbers),
            (OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CATEGORIES),
        )
        self.model = make_pipeline(prepare, LogisticRegression(max_iter=2000))
        self.model.fit(train.select(feature_names(train)).to_pandas(), train["churn"].to_numpy())
        return self

    def risk(self, table: pl.DataFrame) -> np.ndarray:
        return self.model.predict_proba(table.select(feature_names(table)).to_pandas())[:, 1]


class Boosted:
    """XGBoost. The last training month decides how many trees are enough, then all training months are used."""

    def fit(self, train: pl.DataFrame) -> "Boosted":
        self.levels = {name: sorted(train[name].unique().to_list()) for name in CATEGORIES}
        settings = {
            "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist", "max_depth": 5,
            "learning_rate": 0.05, "min_child_weight": 20, "subsample": 0.8, "colsample_bytree": 0.8, "seed": SEED,
        }  # fmt: skip
        last = pl.col("month") == train["month"].max()
        older, newest = self.matrix(train.filter(~last)), self.matrix(train.filter(last))
        trial = xgb.train(settings, older, 2000, evals=[(newest, "newest")], early_stopping_rounds=50, verbose_eval=False)
        self.model = xgb.train(settings, self.matrix(train), trial.best_iteration + 1)
        return self

    def matrix(self, table: pl.DataFrame) -> xgb.DMatrix:
        """Categories become numbers in a fixed order. One that was never seen in training becomes a missing value."""
        columns = [
            pl.col(name).replace_strict({level: number for number, level in enumerate(self.levels[name])}, default=None, return_dtype=pl.Float64)
            if name in CATEGORIES
            else pl.col(name).cast(pl.Float64)
            for name in feature_names(table)
        ]
        kinds = ["c" if name in CATEGORIES else "q" for name in feature_names(table)]
        label = table["churn"].to_numpy() if "churn" in table.columns else None
        return xgb.DMatrix(
            table.select(columns).to_numpy(), label=label, feature_names=feature_names(table), feature_types=kinds, enable_categorical=True
        )

    def risk(self, table: pl.DataFrame) -> np.ndarray:
        return self.model.predict(self.matrix(table))

    def reasons(self, table: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """SHAP values: how much each feature moved the log-odds of each member, and the common starting point.

        Starting point plus all values is exactly the prediction of the model.
        """
        values = self.model.predict(self.matrix(table), pred_contribs=True)
        return values[:, :-1], values[:, -1]


MODELS = {"Nobody leaves": NobodyLeaves, "Simple rule": SimpleRule, "Logistic regression": Logistic, "XGBoost": Boosted}


@dataclass(frozen=True)
class Money:
    """What an offer costs and what it brings. These are assumptions, KKBox doesn't publish such numbers."""

    offer: float = 40  # NTD for every member who gets one, also for those who would have stayed
    works: float = 0.2  # share of leavers who stay because of the offer
    month: float = 149  # NTD, the usual monthly price
    months: float = 6  # how long a member who was won back stays

    @property
    def won_back(self) -> float:
        return self.works * self.month * self.months

    def gain(self, churn: np.ndarray, chosen: np.ndarray) -> float:
        """NTD of payments kept, minus the offers, compared with sending none. Other costs are not counted."""
        return float(self.won_back * (churn[chosen] == 1).sum() - self.offer * chosen.sum())


def best_cut_off(churn: np.ndarray, risk: np.ndarray, money: Money) -> float:
    """The lowest risk that still gets an offer. Infinity means that no offer pays off.

    Who has no risk at all never gets one, however many members leave.
    """
    order = np.argsort(-risk, kind="stable")
    gains = np.cumsum(np.where(churn[order] == 1, money.won_back, 0) - money.offer)
    last_of_its_risk = np.append(risk[order][1:] != risk[order][:-1], True)  # equal risks can't be told apart
    gains = np.where(last_of_its_risk & (risk[order] > 0), gains, -np.inf)
    best = int(np.argmax(gains))
    return float(risk[order][best]) if gains[best] > 0 else float("inf")


def score(churn: np.ndarray, risk: np.ndarray, cut_off: float, money: Money) -> dict[str, float | None]:
    chosen = risk >= cut_off
    hits = int((churn[chosen] == 1).sum())
    flat = np.all(risk == risk[0])
    return {
        "auc": 0.5 if flat or churn.all() or not churn.any() else float(roc_auc_score(churn, risk)),
        "average_precision": float(average_precision_score(churn, risk)) if churn.any() else None,
        "precision": hits / int(chosen.sum()) if chosen.any() else None,
        "recall": hits / int(churn.sum()) if churn.any() else None,
        "offers_per_1000": 1000 * float(chosen.mean()),
        "gain_per_1000": 1000 * money.gain(churn, chosen) / len(churn),
        "gain_with_hindsight_per_1000": 1000 * money.gain(churn, risk >= best_cut_off(churn, risk, money)) / len(churn),
        "expected_churn": float(risk.mean()),
    }


def leavers_found(churn: np.ndarray, risk: np.ndarray, offers: int) -> int:
    """How many leavers are among the members with the highest risk, if this many get an offer."""
    return int(churn[np.argsort(-risk, kind="stable")[:offers]].sum())


def auc_lead(churn: np.ndarray, better: np.ndarray, other: np.ndarray, rounds: int = 200) -> tuple[float, float]:
    """95 % interval of the AUC difference, from drawing the members again and again."""
    chance = np.random.default_rng(SEED)
    leads = []
    for _ in range(rounds):
        drawn = chance.integers(0, len(churn), len(churn))
        leads.append(roc_auc_score(churn[drawn], better[drawn]) - roc_auc_score(churn[drawn], other[drawn]))
    return float(np.quantile(leads, 0.025)), float(np.quantile(leads, 0.975))
