"""Automated tests for Phase 2 data pipeline: loading, splitting, preprocessing, and alignment."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.feature_split import build_default_feature_mapping, validate_feature_mapping
from src.data.load_dataset import load_train_test_datasets
from src.data.preprocessing import TabularPreprocessor


def test_dataset_loading_and_schema() -> None:
    train_df, test_df = load_train_test_datasets("NSL-KDD99", "KDDTrain+.txt", "KDDTest+.txt")
    assert len(train_df) == 125973
    assert len(test_df) == 22544
    assert list(train_df.columns) == list(test_df.columns)
    assert "class" in train_df.columns


def test_feature_mapping_and_disjointness() -> None:
    train_df, test_df = load_train_test_datasets("NSL-KDD99", "KDDTrain+.txt", "KDDTest+.txt")
    mapping = build_default_feature_mapping()
    validate_feature_mapping(mapping, train_df, test_df)
    assert len(mapping["X"]) == 9
    assert len(mapping["W"]) == 32


def test_preprocessing_reversibility_and_no_nans() -> None:
    train_df, test_df = load_train_test_datasets("NSL-KDD99", "KDDTrain+.txt", "KDDTest+.txt")
    mapping = build_default_feature_mapping()
    x_cols = [f["name"] for f in mapping["X"]]
    w_cols = [f["name"] for f in mapping["W"]]

    prep = TabularPreprocessor(mapping, numerical_scaler="standard", log1p_skewed_features=True)
    prep.fit(train_df[x_cols], train_df[w_cols])

    x_test_arr = prep.transform_X(test_df[x_cols].iloc[:100])
    w_test_arr = prep.transform_W(test_df[w_cols].iloc[:100])

    assert x_test_arr.shape == (100, prep.x_dim)
    assert w_test_arr.shape == (100, prep.w_dim)
    assert np.all(np.isfinite(x_test_arr))
    assert np.all(np.isfinite(w_test_arr))

    w_rec_df = prep.inverse_transform_W(w_test_arr, threshold_binary=True, clip_bounds=True)
    assert list(w_rec_df.columns) == w_cols
    assert np.allclose(w_rec_df.to_numpy(), test_df[w_cols].iloc[:100].to_numpy(), atol=1e-3)


def test_saved_split_alignment() -> None:
    train_x_path = Path("data/train/X_train.csv")
    train_w_path = Path("data/train/W_train.csv")
    test_x_path = Path("data/test/X_test.csv")
    test_w_path = Path("data/test/W_test.csv")
    if train_x_path.exists() and train_w_path.exists():
        assert len(pd.read_csv(train_x_path)) == len(pd.read_csv(train_w_path))
    if test_x_path.exists() and test_w_path.exists():
        assert len(pd.read_csv(test_x_path)) == len(pd.read_csv(test_w_path))
