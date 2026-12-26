"""Three detectors behind one interface: raw score -> calibrated probability -> decision."""

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import DMatrix, XGBClassifier

from driftguard.evaluation.metrics import Costs, choose_threshold

CATEGORIES = ("hour", "weekday", "mcc")
SKEWED = ("amount", "amount_vs_usual", "tx_last_hour", "spend_last_hour", "minutes_since_last")


def signed_log(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.log1p(np.abs(x))


class RuleScorer(BaseEstimator):
    """Phase 1 rule: amount against the customer's usual. Nothing is learned."""

    def __init__(self, features: tuple[str, ...]):
        self.features = features

    def fit(self, x: np.ndarray, y: np.ndarray) -> "RuleScorer":
        return self

    def margin(self, x: np.ndarray) -> np.ndarray:
        ratio = np.nan_to_num(x[:, self.features.index("amount_vs_usual")], nan=1.0)
        return np.log(np.clip(ratio, 1e-3, None))


class LogisticScorer(BaseEstimator):
    """Straight-line model. `balanced` makes the few frauds count as much as honest rows."""

    def __init__(self, features: tuple[str, ...]):
        self.features = features

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticScorer":
        def where(names):
            return [i for i, f in enumerate(self.features) if f in names]

        other = [f for f in self.features if f not in CATEGORIES + SKEWED]
        fill = SimpleImputer(strategy="median", add_indicator=True)
        columns = ColumnTransformer(
            [
                (
                    "skewed",
                    make_pipeline(FunctionTransformer(signed_log), fill, StandardScaler()),
                    where(SKEWED),
                ),
                ("other", make_pipeline(fill, StandardScaler()), where(other)),
                ("category", OneHotEncoder(handle_unknown="ignore"), where(CATEGORIES)),
            ]
        )
        self.model_ = make_pipeline(
            columns, LogisticRegression(class_weight="balanced", max_iter=500)
        ).fit(x, y)
        return self

    def margin(self, x: np.ndarray) -> np.ndarray:
        return self.model_.decision_function(x)


class XgboostScorer(BaseEstimator):
    """Boosted trees. MCC stays a plain number: trees can still isolate single codes."""

    def __init__(self, features: tuple[str, ...], params: dict):
        self.features = features
        self.params = params

    def fit(self, x: np.ndarray, y: np.ndarray, **kwargs) -> "XgboostScorer":
        self.model_ = XGBClassifier(tree_method="hist", **self.params).fit(x, y, **kwargs)
        return self

    def margin(self, x: np.ndarray) -> np.ndarray:
        return self.model_.predict(x, output_margin=True)

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """SHAP values: how far each feature moved the raw score, plus a final base column.

        XGBoost has the exact tree method built in. Each row adds up to its raw score.
        """
        # One thread: this explains single live rows, where starting 16 threads costs more.
        data = DMatrix(np.asarray(x, np.float32), nthread=1)
        return self.model_.get_booster().predict(data, pred_contribs=True)


class FraudModel(BaseEstimator):
    """A scorer plus its calibration and threshold, saved together so they cannot be mixed up."""

    def __init__(self, scorer):
        self.scorer = scorer

    def _margin(self, x: np.ndarray) -> np.ndarray:
        # Same number type for a whole training table and for one live row.
        return np.asarray(self.scorer.margin(np.asarray(x, np.float32)), np.float64)

    def fit(self, x: np.ndarray, y: np.ndarray, **kwargs) -> "FraudModel":
        self.scorer.fit(np.asarray(x, np.float32), y, **kwargs)
        return self

    def calibrate(
        self,
        x: np.ndarray,
        y: np.ndarray,
        amounts: np.ndarray,
        costs: Costs,
        weight: np.ndarray | None = None,
    ) -> "FraudModel":
        """Platt scaling, then the cheapest threshold, on rows the scorer never trained on.

        Weighting frauds inflates raw scores. Platt scaling fits two numbers to undo that
        and, unlike isotonic regression, keeps the ranking exactly the same.
        """
        margin = self._margin(x)
        self.calibrator_ = LogisticRegression(alpha=0.0).fit(
            margin.reshape(-1, 1), y, sample_weight=weight
        )
        if self.calibrator_.coef_[0, 0] <= 0:
            raise ValueError("Scores are unrelated or reversed on the calibration period")
        self.threshold_ = choose_threshold(y, self.predict_proba(x)[:, 1], amounts, costs, weight)
        return self

    def uncalibrated(self, x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-self._margin(x)))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.calibrator_.predict_proba(self._margin(x).reshape(-1, 1))

    def predict(self, x: np.ndarray) -> np.ndarray:
        """1 = flag as fraud."""
        return (self.predict_proba(x)[:, 1] >= self.threshold_).astype(int)
