"""Phase 2 source schema, grouping, preprocessing and row alignment."""

import numpy as np
import pandas as pd
import pytest

from src.data.feature_split import (
    EXCLUDED, RATES, W_FEATURES, X_FEATURES, build_default_feature_mapping, encode_labels, load_pool,
    partition_groups, read_partition,
)
from src.data.preprocessing import ConditionalPreprocessor
from src.utils.config import load_yaml_config


@pytest.fixture(scope="module")
def dataset():
    config = load_yaml_config("configs/data.yaml")
    pool, audit = load_pool(config)
    return config, pool, audit


def test_dataset_and_mapping(dataset):
    config, pool, audit = dataset
    assert audit["source_counts"] == {"KDDTrain+.txt": 125973, "KDDTest+.txt": 22544}
    assert len(pool) == 148517
    mapping = build_default_feature_mapping()
    assert [row["name"] for row in mapping["X"]] == X_FEATURES
    assert len(X_FEATURES) == 5 and len(W_FEATURES) == 32
    assert len(set(X_FEATURES + W_FEATURES + EXCLUDED)) == 41
    assert audit["modelling_records"]["duplicate_groups"] > 0
    assert audit["su_attempted_values"] == [0, 1, 2]
    _, actual = encode_labels(pd.Series([" normal.  ", "neptune.."]))
    assert actual.tolist() == [0, 1]
    with pytest.raises(ValueError):
        encode_labels(pd.Series(["invalid"]))


def test_five_holds_keep_duplicates_together(dataset):
    cfg, pool, _ = dataset
    proportions = pool.Y.mean()
    results = []
    for seed in cfg["splits"]["seeds"]:
        parts = partition_groups(pool, seed, 0.2, 0.2)
        again = partition_groups(pool, seed, 0.2, 0.2)
        group_sets = [set(part.group_id) for part in parts.values()]
        assert all(not a & b for i, a in enumerate(group_sets) for b in group_sets[:i])
        row_sets = [set(part.row_id) for part in parts.values()]
        assert sum(map(len, row_sets)) == len(set.union(*row_sets)) == len(pool)
        for key, part in parts.items():
            assert part.row_id.equals(again[key].row_id)
            assert abs(part.Y.mean() - proportions) < 0.02
        results.append(set(parts["test"].row_id))
    assert len(results) == 5 and 0 < len(results[0] & results[1]) < len(results[0])


def test_train_only_and_alignment(dataset, tmp_path):
    _, pool, _ = dataset
    parts = partition_groups(pool, 42, 0.2, 0.2)
    train = parts["train"]
    prep = ConditionalPreprocessor(build_default_feature_mapping(), rate_features=RATES)
    prep.fit(train[X_FEATURES], train[W_FEATURES])
    assert prep.constant_values == {"num_outbound_cmds": 0.0}
    assert np.allclose(prep.raw_scale, train[W_FEATURES].to_numpy(dtype=float).std(axis=0))
    rows = parts["test"].iloc[:100]
    condition = prep.condition(rows[X_FEATURES], rows.Y.to_numpy())
    assert np.array_equal(condition[:, -1], rows.Y)
    assert not any(name in EXCLUDED for name in prep.get_metadata()["conditioning"])
    transformed = prep.transform_W(rows[W_FEATURES])
    decoded, _ = prep.decode(transformed, np.random.default_rng(8))
    assert np.allclose(decoded, rows[W_FEATURES])
    outlier = rows[W_FEATURES].head(1).copy()
    name = prep.w_log1p_cols[0]
    outlier[name] = 2 * prep.w_train_maxs[name] + 1
    inverse = prep.inverse_transform_W(prep.transform_W(outlier))
    assert np.allclose(inverse, outlier, atol=2e-5)
    unseen = rows[X_FEATURES].head(1).assign(protocol_type="unknown")
    n_protocols = len(prep.x_cat_encoder.categories_[0])
    assert np.all(prep.condition(unseen, np.array([1]))[:, -1-n_protocols:-1] == 0)
    split = tmp_path / "split_01"
    (split / "test").mkdir(parents=True)
    for prefix, cols in (("X", X_FEATURES), ("Y", ["Y"]), ("W", W_FEATURES), ("metadata", ["source_file"])):
        shuffled = rows.iloc[::-1] if prefix == "Y" else rows
        shuffled[["row_id", *cols]].to_csv(split / "test" / f"{prefix}_test.csv", index=False)
    with pytest.raises(ValueError, match="Unaligned"):
        read_partition(split, "test")
