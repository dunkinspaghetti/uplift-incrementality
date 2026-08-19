"""Meta-learners for Individual Treatment Effect (ITE) / Uplift estimation.

Implements:
- S-Learner (Single model with treatment indicator feature)
- T-Learner (Two separate models, one per treatment arm)
- X-Learner (Two-stage crossover counterfactual imputation with propensity weighting)
"""

import copy
import numpy as np
import pandas as pd
from typing import Optional, Union, Tuple, Dict, Any
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


class BaseUpliftLearner:
    """Abstract Base Class for Uplift Meta-Learners."""

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        treatment: Union[np.ndarray, pd.Series],
    ) -> "BaseUpliftLearner":
        raise NotImplementedError

    def predict_uplift(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        raise NotImplementedError

    def _ensure_numpy(self, data: Any) -> np.ndarray:
        if isinstance(data, (pd.DataFrame, pd.Series)):
            return data.values
        return np.asarray(data)


class SLearner(BaseUpliftLearner):
    """S-Learner (Single Model).

    Fits a single model on features X concatenated with treatment indicator W:
        mu(X, W) = E[Y | X, W]
    Uplift is estimated by evaluating the model under W=1 and W=0:
        tau_S(X) = mu(X, 1) - mu(X, 0)

    Caution:
        Subject to regularization bias; if treatment effect is small relative to baseline,
        regularization (e.g. L1/L2 penalties or tree depth limits) may shrink the treatment
        split/coefficient to zero, resulting in zero predicted uplift across all units.
    """

    def __init__(
        self,
        base_estimator: Optional[BaseEstimator] = None,
        is_classification: bool = True,
    ):
        self.is_classification = is_classification
        if base_estimator is None:
            self.base_estimator = (
                LogisticRegression(max_iter=1000, random_state=42)
                if is_classification
                else RandomForestRegressor(n_estimators=100, random_state=42)
            )
        else:
            self.base_estimator = clone(base_estimator)
        self.model: Optional[BaseEstimator] = None

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        treatment: Union[np.ndarray, pd.Series],
    ) -> "SLearner":
        X_arr = self._ensure_numpy(X)
        y_arr = self._ensure_numpy(y).ravel()
        w_arr = self._ensure_numpy(treatment).reshape(-1, 1)

        # Concatenate treatment indicator as a feature
        X_with_w = np.hstack([X_arr, w_arr])

        self.model = clone(self.base_estimator)
        self.model.fit(X_with_w, y_arr)
        return self

    def predict_counterfactuals(
        self, X: Union[np.ndarray, pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict potential outcomes under control (Y0) and treatment (Y1)."""
        if self.model is None:
            raise ValueError("SLearner must be fitted before predicting.")

        X_arr = self._ensure_numpy(X)
        n = len(X_arr)

        X_w1 = np.hstack([X_arr, np.ones((n, 1))])
        X_w0 = np.hstack([X_arr, np.zeros((n, 1))])

        if self.is_classification and hasattr(self.model, "predict_proba"):
            y1_pred = self.model.predict_proba(X_w1)[:, 1]
            y0_pred = self.model.predict_proba(X_w0)[:, 1]
        else:
            y1_pred = self.model.predict(X_w1)
            y0_pred = self.model.predict(X_w0)

        return y0_pred, y1_pred

    def predict_uplift(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Predict individual treatment effect: tau(X) = E[Y|X, W=1] - E[Y|X, W=0]."""
        y0_pred, y1_pred = self.predict_counterfactuals(X)
        return y1_pred - y0_pred


class TLearner(BaseUpliftLearner):
    """T-Learner (Two Models).

    Fits two separate models:
        mu_1(X) = E[Y | X, W=1] (on treated arm)
        mu_0(X) = E[Y | X, W=0] (on control arm)
    Uplift is estimated as:
        tau_T(X) = mu_1(X) - mu_0(X)

    Caution:
        Each model sees only a subset of data (N1 and N0). Estimation errors in mu_1 and mu_0
        compound in the difference rather than cancelling out, potentially leading to higher
        variance when arms are small or imbalanced.
    """

    def __init__(
        self,
        base_estimator: Optional[BaseEstimator] = None,
        estimator_0: Optional[BaseEstimator] = None,
        estimator_1: Optional[BaseEstimator] = None,
        is_classification: bool = True,
    ):
        self.is_classification = is_classification
        default_est = (
            LogisticRegression(max_iter=1000, random_state=42)
            if is_classification
            else RandomForestRegressor(n_estimators=100, random_state=42)
        )

        self.model_0 = clone(estimator_0 if estimator_0 is not None else (base_estimator or default_est))
        self.model_1 = clone(estimator_1 if estimator_1 is not None else (base_estimator or default_est))

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        treatment: Union[np.ndarray, pd.Series],
    ) -> "TLearner":
        X_arr = self._ensure_numpy(X)
        y_arr = self._ensure_numpy(y).ravel()
        w_arr = self._ensure_numpy(treatment).ravel()

        mask_1 = (w_arr == 1)
        mask_0 = (w_arr == 0)

        if mask_1.sum() == 0 or mask_0.sum() == 0:
            raise ValueError("Both treated and control units are required to fit TLearner.")

        self.model_1.fit(X_arr[mask_1], y_arr[mask_1])
        self.model_0.fit(X_arr[mask_0], y_arr[mask_0])
        return self

    def predict_counterfactuals(
        self, X: Union[np.ndarray, pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_arr = self._ensure_numpy(X)

        if self.is_classification and hasattr(self.model_1, "predict_proba"):
            y1_pred = self.model_1.predict_proba(X_arr)[:, 1]
            y0_pred = self.model_0.predict_proba(X_arr)[:, 1]
        else:
            y1_pred = self.model_1.predict(X_arr)
            y0_pred = self.model_0.predict(X_arr)

        return y0_pred, y1_pred

    def predict_uplift(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        y0_pred, y1_pred = self.predict_counterfactuals(X)
        return y1_pred - y0_pred


class XLearner(BaseUpliftLearner):
    """X-Learner (Crossover Imputation with Propensity Weighting).

    Reference: Künzel, Sekhon, Bickel, Yu (PNAS 2019).
    Algorithm:
    1. Stage 1: Fit base models mu_0(X) on (X0, Y0) and mu_1(X) on (X1, Y1).
    2. Stage 2: Impute counterfactuals for each arm:
         D_1 = Y_1 - mu_0(X_1)   (imputed effect on treated)
         D_0 = mu_1(X_0) - Y_0   (imputed effect on control)
    3. Stage 3: Fit effect models:
         tau_1(X) on (X_1, D_1)
         tau_0(X) on (X_0, D_0)
    4. Stage 4: Estimate propensity e(X) = P(W=1 | X).
    5. Final Uplift:
         tau_X(X) = e(X) * tau_0(X) + (1 - e(X)) * tau_1(X)

    Advantage:
        Particularly effective in imbalanced treatment arm settings (e.g. 85% treated / 15% control),
        as the imputed effects cross-leverage the larger arm's counterfactuals.
    """

    def __init__(
        self,
        base_estimator: Optional[BaseEstimator] = None,
        effect_estimator: Optional[BaseEstimator] = None,
        propensity_estimator: Optional[BaseEstimator] = None,
        is_classification: bool = True,
    ):
        self.is_classification = is_classification

        default_base = (
            LogisticRegression(max_iter=1000, random_state=42)
            if is_classification
            else RandomForestRegressor(n_estimators=100, random_state=42)
        )
        default_effect = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
        default_propensity = LogisticRegression(max_iter=1000, random_state=42)

        self.mu_0 = clone(base_estimator if base_estimator is not None else default_base)
        self.mu_1 = clone(base_estimator if base_estimator is not None else default_base)
        self.tau_0_model = clone(effect_estimator if effect_estimator is not None else default_effect)
        self.tau_1_model = clone(effect_estimator if effect_estimator is not None else default_effect)
        self.propensity_model = clone(propensity_estimator if propensity_estimator is not None else default_propensity)

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        treatment: Union[np.ndarray, pd.Series],
    ) -> "XLearner":
        X_arr = self._ensure_numpy(X)
        y_arr = self._ensure_numpy(y).ravel()
        w_arr = self._ensure_numpy(treatment).ravel()

        mask_1 = (w_arr == 1)
        mask_0 = (w_arr == 0)

        X_1, y_1 = X_arr[mask_1], y_arr[mask_1]
        X_0, y_0 = X_arr[mask_0], y_arr[mask_0]

        # Stage 1: Fit base models mu_0 and mu_1
        self.mu_0.fit(X_0, y_0)
        self.mu_1.fit(X_1, y_1)

        # Predict counterfactuals for each group
        if self.is_classification and hasattr(self.mu_0, "predict_proba"):
            mu_0_pred_on_1 = self.mu_0.predict_proba(X_1)[:, 1]
            mu_1_pred_on_0 = self.mu_1.predict_proba(X_0)[:, 1]
        else:
            mu_0_pred_on_1 = self.mu_0.predict(X_1)
            mu_1_pred_on_0 = self.mu_1.predict(X_0)

        # Stage 2: Impute counterfactual treatment effects
        D_1 = y_1 - mu_0_pred_on_1
        D_0 = mu_1_pred_on_0 - y_0

        # Stage 3: Fit effect models on the imputed differences
        self.tau_1_model.fit(X_1, D_1)
        self.tau_0_model.fit(X_0, D_0)

        # Stage 4: Fit propensity model
        self.propensity_model.fit(X_arr, w_arr)
        return self

    def predict_propensity(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        X_arr = self._ensure_numpy(X)
        if hasattr(self.propensity_model, "predict_proba"):
            return self.propensity_model.predict_proba(X_arr)[:, 1]
        return np.clip(self.propensity_model.predict(X_arr), 0.01, 0.99)

    def predict_uplift(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        X_arr = self._ensure_numpy(X)

        tau_0_pred = self.tau_0_model.predict(X_arr)
        tau_1_pred = self.tau_1_model.predict(X_arr)
        e = self.predict_propensity(X_arr)

        # Convex combination weighted by propensity:
        # For high treated propensity e(X) -> uses tau_0 (imputed from control)
        # For low treated propensity (1-e) -> uses tau_1 (imputed from treated)
        tau_x = e * tau_0_pred + (1.0 - e) * tau_1_pred
        return tau_x
