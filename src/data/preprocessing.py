"""Reversible preprocessing pipelines for X (inexpensive) and W (expensive) features."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

from src.utils.logger import get_logger

logger = get_logger(__name__)


class TabularPreprocessor:
    """Fits and applies separate reversible transformations for X and W.

    Fit is strictly performed on training data only to prevent train/test leakage.
    """

    def __init__(
        self,
        feature_mapping: dict[str, Any],
        numerical_scaler: str = "standard",
        log1p_skewed_features: bool = True,
        skewness_threshold: float = 2.0,
        rate_features: list[str] | None = None,
        clip_rates_to_unit_interval: bool = True,
    ) -> None:
        self.feature_mapping = feature_mapping
        self.numerical_scaler_type = numerical_scaler
        self.log1p_skewed_features = log1p_skewed_features
        self.skewness_threshold = skewness_threshold
        self.rate_features = set(rate_features or [])
        self.clip_rates_to_unit_interval = clip_rates_to_unit_interval

        # Feature lists by group and type
        self.x_features: list[str] = [f["name"] for f in feature_mapping["X"]]
        self.x_numerical: list[str] = [f["name"] for f in feature_mapping["X"] if f["type"] == "numerical"]
        self.x_categorical: list[str] = [f["name"] for f in feature_mapping["X"] if f["type"] == "categorical"]
        self.x_binary: list[str] = [f["name"] for f in feature_mapping["X"] if f["type"] == "binary"]

        self.w_features: list[str] = [f["name"] for f in feature_mapping["W"]]
        self.w_numerical: list[str] = [f["name"] for f in feature_mapping["W"] if f["type"] == "numerical"]
        self.w_binary: list[str] = [f["name"] for f in feature_mapping["W"] if f["type"] == "binary"]
        self.w_categorical: list[str] = [f["name"] for f in feature_mapping["W"] if f["type"] == "categorical"]

        # Fitted transformers
        self.x_num_scaler = self._make_scaler()
        self.x_cat_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.w_num_scaler = self._make_scaler()

        self.x_log1p_cols: list[str] = []
        self.w_log1p_cols: list[str] = []
        self.w_non_negative_cols: set[str] = set()
        self.w_train_mins: dict[str, float] = {}
        self.w_train_maxs: dict[str, float] = {}

        self.x_transformed_names: list[str] = []
        self.w_transformed_names: list[str] = []
        self.is_fitted: bool = False

    def _make_scaler(self) -> StandardScaler | MinMaxScaler:
        if self.numerical_scaler_type == "minmax":
            return MinMaxScaler()
        if self.numerical_scaler_type == "standard":
            return StandardScaler()
        raise ValueError(f"Unsupported numerical_scaler: {self.numerical_scaler_type}")

    def _detect_log1p_cols(self, df: pd.DataFrame, cols: list[str]) -> list[str]:
        if not self.log1p_skewed_features or not cols:
            return []
        log_cols: list[str] = []
        for col in cols:
            series = df[col].astype(float)
            if series.min() >= 0.0 and series.nunique() > 2:
                skew = float(series.skew())
                if np.isfinite(skew) and abs(skew) > self.skewness_threshold:
                    log_cols.append(col)
        return log_cols

    def fit(self, x_train_df: pd.DataFrame, w_train_df: pd.DataFrame) -> "TabularPreprocessor":
        """Fit X and W preprocessors on training data only."""
        # --- X ---
        self.x_log1p_cols = self._detect_log1p_cols(x_train_df, self.x_numerical)
        if self.x_numerical:
            x_num = x_train_df[self.x_numerical].astype(float).copy()
            for col in self.x_log1p_cols:
                x_num[col] = np.log1p(np.clip(x_num[col].values, a_min=0.0, a_max=None))
            self.x_num_scaler.fit(x_num.values)

        if self.x_categorical:
            self.x_cat_encoder.fit(x_train_df[self.x_categorical].astype(str))

        x_cat_names = (
            list(self.x_cat_encoder.get_feature_names_out(self.x_categorical))
            if self.x_categorical
            else []
        )
        self.x_transformed_names = self.x_numerical + self.x_binary + x_cat_names

        # --- W ---
        self.w_log1p_cols = self._detect_log1p_cols(w_train_df, self.w_numerical)
        if self.w_numerical:
            w_num = w_train_df[self.w_numerical].astype(float).copy()
            for col in self.w_numerical:
                col_min = float(w_num[col].min())
                col_max = float(w_num[col].max())
                self.w_train_mins[col] = col_min
                self.w_train_maxs[col] = col_max
                if col_min >= 0.0:
                    self.w_non_negative_cols.add(col)
            for col in self.w_log1p_cols:
                w_num[col] = np.log1p(np.clip(w_num[col].values, a_min=0.0, a_max=None))
            self.w_num_scaler.fit(w_num.values)

        self.w_transformed_names = self.w_numerical + self.w_binary
        self.is_fitted = True

        logger.info(
            "Fitted TabularPreprocessor: X_dim=%d (log1p=%s), W_dim=%d (num=%d, bin=%d, log1p=%d cols)",
            len(self.x_transformed_names),
            self.x_log1p_cols,
            len(self.w_transformed_names),
            len(self.w_numerical),
            len(self.w_binary),
            len(self.w_log1p_cols),
        )
        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted before calling transform.")

    def transform_X(self, x_df: pd.DataFrame) -> np.ndarray:
        """Transform raw X DataFrame into model-ready float32 numpy array."""
        self._check_fitted()
        parts: list[np.ndarray] = []

        if self.x_numerical:
            x_num = x_df[self.x_numerical].astype(float).copy()
            for col in self.x_log1p_cols:
                x_num[col] = np.log1p(np.clip(x_num[col].values, a_min=0.0, a_max=None))
            parts.append(self.x_num_scaler.transform(x_num.values))

        if self.x_binary:
            x_bin = x_df[self.x_binary].astype(float).values
            parts.append(x_bin)

        if self.x_categorical:
            x_cat = self.x_cat_encoder.transform(x_df[self.x_categorical].astype(str))
            parts.append(x_cat)

        return np.hstack(parts).astype(np.float32)

    def transform_W(self, w_df: pd.DataFrame) -> np.ndarray:
        """Transform raw W DataFrame into model-ready float32 numpy array."""
        self._check_fitted()
        parts: list[np.ndarray] = []

        if self.w_numerical:
            w_num = w_df[self.w_numerical].astype(float).copy()
            for col in self.w_log1p_cols:
                w_num[col] = np.log1p(np.clip(w_num[col].values, a_min=0.0, a_max=None))
            parts.append(self.w_num_scaler.transform(w_num.values))

        if self.w_binary:
            w_bin = w_df[self.w_binary].astype(float).values
            parts.append(w_bin)

        return np.hstack(parts).astype(np.float32)

    def inverse_transform_W(
        self,
        w_array: np.ndarray,
        threshold_binary: bool = True,
        clip_bounds: bool = True,
    ) -> pd.DataFrame:
        """Recover original-scale W DataFrame from model output array.

        Args:
            w_array: Array of shape ``(N, W_transformed_dim)``.
            threshold_binary: If True, threshold binary features at 0.5 into ``{0, 1}``.
            clip_bounds: If True, clip rate features to ``[0, 1]`` and non-negative
                features to ``>= 0``.

        Returns:
            DataFrame with columns ordered as ``self.w_features``.
        """
        self._check_fitted()
        if w_array.ndim != 2 or w_array.shape[1] != len(self.w_transformed_names):
            raise ValueError(
                f"Expected shape (N, {len(self.w_transformed_names)}), got {w_array.shape}"
            )

        n_num = len(self.w_numerical)
        result: dict[str, np.ndarray] = {}

        if n_num > 0:
            w_num_scaled = w_array[:, :n_num]
            w_num_inv = self.w_num_scaler.inverse_transform(w_num_scaled)
            for idx, col in enumerate(self.w_numerical):
                vals = w_num_inv[:, idx].astype(np.float64)
                if col in self.w_log1p_cols:
                    # Guard against exponential overflow in expm1 when generative models extrapolate
                    max_log = np.log1p(max(self.w_train_maxs.get(col, 1e6), 0.0))
                    vals = np.expm1(np.clip(vals, a_min=0.0, a_max=max_log))
                if clip_bounds:
                    if col in self.rate_features and self.clip_rates_to_unit_interval:
                        vals = np.clip(vals, 0.0, 1.0)
                    elif col in self.w_non_negative_cols:
                        vals = np.clip(vals, 0.0, None)
                result[col] = vals

        if self.w_binary:
            w_bin_raw = w_array[:, n_num:]
            for idx, col in enumerate(self.w_binary):
                vals = np.clip(w_bin_raw[:, idx], 0.0, 1.0)
                if threshold_binary:
                    vals = (vals >= 0.5).astype(np.float64)
                result[col] = vals

        return pd.DataFrame(result)[self.w_features]

    @property
    def x_dim(self) -> int:
        return len(self.x_transformed_names)

    @property
    def w_dim(self) -> int:
        return len(self.w_transformed_names)

    @property
    def w_num_dim(self) -> int:
        return len(self.w_numerical)

    @property
    def w_bin_dim(self) -> int:
        return len(self.w_binary)

    def get_metadata(self) -> dict[str, Any]:
        """Return serializable preprocessing metadata."""
        return {
            "x_dim": self.x_dim,
            "w_dim": self.w_dim,
            "w_num_dim": self.w_num_dim,
            "w_bin_dim": self.w_bin_dim,
            "x_numerical": self.x_numerical,
            "x_binary": self.x_binary,
            "x_categorical": self.x_categorical,
            "x_log1p_cols": self.x_log1p_cols,
            "w_numerical": self.w_numerical,
            "w_binary": self.w_binary,
            "w_log1p_cols": self.w_log1p_cols,
            "numerical_scaler": self.numerical_scaler_type,
            "x_transformed_names": self.x_transformed_names,
            "w_transformed_names": self.w_transformed_names,
        }

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, out_path)
        logger.info("Saved TabularPreprocessor to %s", out_path)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "TabularPreprocessor":
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Preprocessor file not found: {in_path}")
        return joblib.load(in_path)


def save_preprocessing_metadata(metadata: dict[str, Any], path: str | Path) -> Path:
    """Save preprocessing metadata JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return out_path


class ConditionalPreprocessor(TabularPreprocessor):
    """Training-fitted transform and raw-scale decoding for Phase 2."""

    def fit(self, x_train_df, w_train_df):
        super().fit(x_train_df, w_train_df)
        values = w_train_df[self.w_features].to_numpy(dtype=np.float64)
        series = x_train_df.loc[x_train_df.duration > 0, "duration"]
        self.duration_cuts = sorted(set(series.quantile([0.25, 0.50, 0.75]).tolist())) if len(series) else []
        self.raw_scale = values.std(axis=0)
        self.constant_values = {
            name: float(values[0, j])
            for j, name in enumerate(self.w_features)
            if np.all(values[:, j] == values[0, j])
        }
        self.zero_fractions = dict(zip(self.w_features, (values == 0).mean(axis=0).tolist()))
        self.raw_scale[list(map(self.w_features.index, self.constant_values))] = 0
        self.raw_order = [self.w_transformed_names.index(name) for name in self.w_features]
        return self

    def condition(self, x_df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        if list(x_df.columns) != self.x_features:
            raise ValueError(f"X must contain exactly these ordered columns: {self.x_features}")
        y = np.asarray(y)
        if y.shape != (len(x_df),) or not np.isin(y, [0, 1]).all():
            raise ValueError("Provide one binary Y value per row.")
        protocols = x_df["protocol_type"]
        if not protocols.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError("protocol_type must be a nonempty string.")
        counts = x_df[self.x_numerical + self.x_binary].to_numpy(dtype=float)
        if (not np.isfinite(counts).all() or (counts < 0).any()
                or (counts != np.rint(counts)).any() or not x_df["land"].isin([0, 1]).all()):
            raise ValueError("Expected nonnegative integer X counts and binary land.")
        return np.column_stack((self.transform_X(x_df), y.astype(np.float32)))

    def get_metadata(self) -> dict[str, Any]:
        return {**super().get_metadata(), "conditioning": self.x_transformed_names + ["Y"],
                "raw_W_order": self.w_features, "unknown_protocol": "all-zero one-hot",
                "constant_W": self.constant_values, "train_zero_fractions": self.zero_fractions,
                "train_duration_positive_quantiles": self.duration_cuts,
                "train_W_raw_scale": self.raw_scale.tolist()}

    def inverse_transform_W(self, w_array, threshold_binary=False, clip_bounds=False):
        """Invert the fitted transform independently of generated-value projection."""
        self._check_fitted()
        w_array = np.asarray(w_array, dtype=np.float64)
        if w_array.ndim != 2 or w_array.shape[1] != self.w_dim:
            raise ValueError(f"Expected shape (N, {self.w_dim}), got {w_array.shape}.")
        if clip_bounds:
            return super().inverse_transform_W(w_array, threshold_binary, clip_bounds)
        numeric = self.w_num_scaler.inverse_transform(w_array[:, :self.w_num_dim])
        for name in self.w_log1p_cols:
            idx = self.w_numerical.index(name)
            numeric[:, idx] = np.expm1(numeric[:, idx])
        binary = w_array[:, self.w_num_dim:]
        if threshold_binary:
            binary = binary >= 0.5
        return pd.DataFrame(np.column_stack((numeric, binary))[:, self.raw_order], columns=self.w_features)

    def decode(self, outputs: np.ndarray, rng: np.random.Generator | None,
               binary_probabilities: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return raw values and per-feature pre-projection violations.

        A supplied RNG requests a stochastic draw. Otherwise return point values
        and preserve binary probabilities for baselines with probability heads.
        """
        if outputs.shape[-1] != self.w_dim:
            raise ValueError("Output schema does not match the fitted W transform.")
        shape = outputs.shape
        flat = outputs.reshape(-1, self.w_dim)
        split = self.w_num_dim
        numbers = self.w_num_scaler.inverse_transform(flat[:, :split].astype(np.float64))
        binaries = flat[:, split:]
        invalid = np.zeros(flat.shape, dtype=bool)
        for j, name in enumerate(self.w_numerical):
            values = numbers[:, j]
            upper = 1.0 if name in self.rate_features else 2.0 if name == "su_attempted" else self.w_train_maxs[name]
            if name in self.w_log1p_cols:
                upper_log = np.log1p(upper)
                invalid[:, j] = ~np.isfinite(values) | (values < -1e-6) | (values > upper_log + 1e-6)
                values = np.expm1(np.clip(values, 0, upper_log))
            else:
                invalid[:, j] = ~np.isfinite(values) | (values < -1e-6) | (values > upper + 1e-6)
                values = np.clip(values, 0, upper)
            integral = name not in self.rate_features
            grid = 1 if integral else 100
            if rng is not None:
                invalid[:, j] |= np.abs(values * grid - np.rint(values * grid)) > 1e-4
                values = np.rint(values * grid) / grid
            numbers[:, j] = values
        invalid[:, split:] = ~np.isfinite(binaries) | (binaries < 0) | (binaries > 1)
        if not binary_probabilities:
            invalid[:, split:] |= (binaries != 0) & (binaries != 1)
        binaries = np.clip(binaries, 0, 1)
        if rng is not None:
            binaries = rng.random(binaries.shape) < binaries if binary_probabilities else binaries >= 0.5
        result = np.column_stack((numbers, binaries))[:, self.raw_order]
        invalid = invalid[:, self.raw_order]
        for name, value in self.constant_values.items():
            j = self.w_features.index(name)
            # Constant positions have a deterministic train-fitted outcome.
            invalid[:, j] |= np.abs(result[:, j] - value) > 1e-6
            result[:, j] = value
        if not np.isfinite(flat).all() or not np.isfinite(result).all():
            raise ValueError("Model emitted non-finite W.")
        return result.reshape(shape).astype(np.float32), invalid.reshape(shape)
