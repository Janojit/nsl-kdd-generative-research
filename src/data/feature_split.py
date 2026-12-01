"""Feature separation, feature_mapping.json generation, and data pipeline runner.

Run via:
    uv run python -m src.data.feature_split
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load_dataset import (
    extract_metadata,
    load_train_test_datasets,
    summarize_dataset,
)
from src.data.preprocessing import TabularPreprocessor, save_preprocessing_metadata
from src.utils.config import load_yaml_config, resolve_path
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_default_feature_mapping() -> dict[str, Any]:
    """Return the primary X/W feature mapping and an alternative grouping for sensitivity analysis."""
    x_features = [
        {"name": "duration", "type": "numerical", "reason": "Basic connection duration"},
        {"name": "protocol_type", "type": "categorical", "reason": "Basic protocol metadata"},
        {"name": "service", "type": "categorical", "reason": "Connection service information"},
        {"name": "flag", "type": "categorical", "reason": "Connection status"},
        {"name": "src_bytes", "type": "numerical", "reason": "Source-to-destination bytes"},
        {"name": "dst_bytes", "type": "numerical", "reason": "Destination-to-source bytes"},
        {"name": "land", "type": "binary", "reason": "Basic connection indicator"},
        {"name": "wrong_fragment", "type": "numerical", "reason": "Basic packet metadata"},
        {"name": "urgent", "type": "numerical", "reason": "Basic packet metadata"},
    ]

    w_features = [
        {"name": "hot", "type": "numerical", "reason": "Application-level suspicious activity"},
        {"name": "num_failed_logins", "type": "numerical", "reason": "Authentication monitoring"},
        {"name": "logged_in", "type": "binary", "reason": "Authentication state"},
        {"name": "num_compromised", "type": "numerical", "reason": "Compromise-related inspection"},
        {"name": "root_shell", "type": "binary", "reason": "Privilege escalation monitoring"},
        {"name": "su_attempted", "type": "numerical", "reason": "Privilege escalation monitoring"},
        {"name": "num_root", "type": "numerical", "reason": "Root activity"},
        {"name": "num_file_creations", "type": "numerical", "reason": "File-system activity"},
        {"name": "num_shells", "type": "numerical", "reason": "Shell activity"},
        {"name": "num_access_files", "type": "numerical", "reason": "Sensitive file access"},
        {"name": "num_outbound_cmds", "type": "numerical", "reason": "Outbound command activity"},
        {"name": "is_host_login", "type": "binary", "reason": "Host-level authentication"},
        {"name": "is_guest_login", "type": "binary", "reason": "Guest authentication"},
        {"name": "count", "type": "numerical", "reason": "Connection aggregation"},
        {"name": "srv_count", "type": "numerical", "reason": "Service-level aggregation"},
        {"name": "serror_rate", "type": "numerical", "reason": "Connection error statistics"},
        {"name": "srv_serror_rate", "type": "numerical", "reason": "Service error statistics"},
        {"name": "rerror_rate", "type": "numerical", "reason": "Connection rejection statistics"},
        {"name": "srv_rerror_rate", "type": "numerical", "reason": "Service rejection statistics"},
        {"name": "same_srv_rate", "type": "numerical", "reason": "Service consistency statistics"},
        {"name": "diff_srv_rate", "type": "numerical", "reason": "Service diversity statistics"},
        {"name": "srv_diff_host_rate", "type": "numerical", "reason": "Host diversity statistics"},
        {"name": "dst_host_count", "type": "numerical", "reason": "Destination host aggregation"},
        {"name": "dst_host_srv_count", "type": "numerical", "reason": "Destination service aggregation"},
        {"name": "dst_host_same_srv_rate", "type": "numerical", "reason": "Destination service consistency"},
        {"name": "dst_host_diff_srv_rate", "type": "numerical", "reason": "Destination service diversity"},
        {"name": "dst_host_same_src_port_rate", "type": "numerical", "reason": "Source port statistics"},
        {"name": "dst_host_srv_diff_host_rate", "type": "numerical", "reason": "Destination host diversity"},
        {"name": "dst_host_serror_rate", "type": "numerical", "reason": "Destination error statistics"},
        {"name": "dst_host_srv_serror_rate", "type": "numerical", "reason": "Destination service error statistics"},
        {"name": "dst_host_rerror_rate", "type": "numerical", "reason": "Destination rejection statistics"},
        {"name": "dst_host_srv_rerror_rate", "type": "numerical", "reason": "Destination service rejection statistics"},
    ]

    return {
        "version": "1.0",
        "description": "Primary NSL-KDD99 inexpensive (X) vs expensive (W) feature grouping.",
        "X": x_features,
        "W": w_features,
        "excluded": [
            {"name": "class", "reason": "Attack label reserved for downstream evaluation"},
            {"name": "difficulty_level", "reason": "Dataset metadata, not a network measurement"},
        ],
        "alternative_groupings": {
            "minimal_header_only": {
                "description": "Sensitivity analysis: only basic header/byte counts in X; move land, wrong_fragment, urgent to W.",
                "X": [f["name"] for f in x_features[:6]],
                "W": [f["name"] for f in x_features[6:]] + [f["name"] for f in w_features],
            }
        },
    }


def validate_feature_mapping(
    feature_mapping: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> None:
    """Validate feature existence, uniqueness, missingness, and X/W disjointness."""
    x_names = [f["name"] for f in feature_mapping["X"]]
    w_names = [f["name"] for f in feature_mapping["W"]]

    if len(x_names) != len(set(x_names)):
        raise ValueError("Duplicate features found in X.")
    if len(w_names) != len(set(w_names)):
        raise ValueError("Duplicate features found in W.")

    overlap = set(x_names) & set(w_names)
    if overlap:
        raise ValueError(f"Overlap between X and W features: {overlap}")

    for name in x_names + w_names:
        if name not in train_df.columns or name not in test_df.columns:
            raise ValueError(f"Feature '{name}' missing from train or test DataFrame.")

    if train_df[x_names + w_names].isna().any().any():
        raise ValueError("Missing values detected in training features.")
    if test_df[x_names + w_names].isna().any().any():
        raise ValueError("Missing values detected in testing features.")

    # Verify binary features only contain {0, 1}
    binary_names = [f["name"] for f in feature_mapping["X"] + feature_mapping["W"] if f["type"] == "binary"]
    for col in binary_names:
        train_vals = set(train_df[col].unique())
        test_vals = set(test_df[col].unique())
        if not train_vals.issubset({0, 1}) or not test_vals.issubset({0, 1}):
            raise ValueError(
                f"Binary feature '{col}' contains non-binary values: train={train_vals}, test={test_vals}"
            )

    logger.info("Feature mapping validated: %d X features, %d W features.", len(x_names), len(w_names))


def compute_descriptive_stats(df: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    """Compute descriptive statistics for numerical and categorical features."""
    stats: dict[str, Any] = {}
    for col in feature_names:
        if pd.api.types.is_numeric_dtype(df[col]):
            s = df[col].astype(float)
            stats[col] = {
                "dtype": str(df[col].dtype),
                "mean": float(s.mean()),
                "std": float(s.std()),
                "min": float(s.min()),
                "median": float(s.median()),
                "max": float(s.max()),
                "skew": float(s.skew()),
                "nunique": int(s.nunique()),
            }
        else:
            vc = df[col].astype(str).value_counts()
            stats[col] = {
                "dtype": str(df[col].dtype),
                "nunique": int(vc.shape[0]),
                "top_categories": vc.head(10).to_dict(),
            }
    return stats


def run_data_pipeline(data_cfg_path: str | Path = "configs/data.yaml") -> dict[str, Any]:
    """Execute the full Phase 1 & Phase 2 data pipeline."""
    cfg = load_yaml_config(data_cfg_path)
    dataset_cfg = cfg["dataset"]
    outputs_cfg = cfg["outputs"]
    prep_cfg = cfg["preprocessing"]

    raw_dir = resolve_path(dataset_cfg["raw_dir"])
    train_df, test_df = load_train_test_datasets(
        raw_dir=raw_dir,
        train_filename=dataset_cfg["train_file"],
        test_filename=dataset_cfg["test_file"],
    )

    feature_mapping = build_default_feature_mapping()
    validate_feature_mapping(feature_mapping, train_df, test_df)

    mapping_path = resolve_path(outputs_cfg["feature_mapping_path"])
    mapping_path.parent.mkdir(parents=True, exist_ok=True)
    with mapping_path.open("w", encoding="utf-8") as f:
        json.dump(feature_mapping, f, indent=2)
    logger.info("Saved feature mapping to %s", mapping_path)

    x_cols = [f["name"] for f in feature_mapping["X"]]
    w_cols = [f["name"] for f in feature_mapping["W"]]

    # Separate X, W, and metadata while preserving exact row alignment
    x_train_df = train_df[x_cols].copy()
    w_train_df = train_df[w_cols].copy()
    meta_train_df = extract_metadata(train_df)

    x_test_df = test_df[x_cols].copy()
    w_test_df = test_df[w_cols].copy()
    meta_test_df = extract_metadata(test_df)

    train_dir = resolve_path(outputs_cfg["train_dir"])
    test_dir = resolve_path(outputs_cfg["test_dir"])
    processed_dir = resolve_path(outputs_cfg["processed_dir"])
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    x_train_df.to_csv(train_dir / "X_train.csv", index=False)
    w_train_df.to_csv(train_dir / "W_train.csv", index=False)
    meta_train_df.to_csv(train_dir / "metadata_train.csv", index=False)

    x_test_df.to_csv(test_dir / "X_test.csv", index=False)
    w_test_df.to_csv(test_dir / "W_test.csv", index=False)
    meta_test_df.to_csv(test_dir / "metadata_test.csv", index=False)
    logger.info("Saved X/W/metadata CSVs to %s and %s", train_dir, test_dir)

    # Fit preprocessor ONLY on training data
    preprocessor = TabularPreprocessor(
        feature_mapping=feature_mapping,
        numerical_scaler=prep_cfg["numerical_scaler"],
        log1p_skewed_features=prep_cfg["log1p_skewed_features"],
        skewness_threshold=prep_cfg["skewness_threshold"],
        rate_features=cfg.get("rate_features", []),
        clip_rates_to_unit_interval=prep_cfg["clip_rates_to_unit_interval"],
    )
    preprocessor.fit(x_train_df, w_train_df)
    preprocessor.save(resolve_path(outputs_cfg["preprocessor_path"]))

    x_train_arr = preprocessor.transform_X(x_train_df)
    w_train_arr = preprocessor.transform_W(w_train_df)
    x_test_arr = preprocessor.transform_X(x_test_df)
    w_test_arr = preprocessor.transform_W(w_test_df)

    # Validate transformed arrays
    for name, arr in [
        ("X_train", x_train_arr),
        ("W_train", w_train_arr),
        ("X_test", x_test_arr),
        ("W_test", w_test_arr),
    ]:
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values found in transformed {name} array.")

    np.save(processed_dir / "X_train.npy", x_train_arr)
    np.save(processed_dir / "W_train.npy", w_train_arr)
    np.save(processed_dir / "X_test.npy", x_test_arr)
    np.save(processed_dir / "W_test.npy", w_test_arr)

    report = {
        "train_summary": summarize_dataset(train_df),
        "test_summary": summarize_dataset(test_df),
        "preprocessing": preprocessor.get_metadata(),
        "train_descriptive_stats": compute_descriptive_stats(train_df, x_cols + w_cols),
    }
    save_preprocessing_metadata(report, resolve_path(outputs_cfg["preprocessing_metadata_path"]))
    logger.info("Data pipeline completed and validated successfully.")
    return report


if __name__ == "__main__":
    run_data_pipeline()
