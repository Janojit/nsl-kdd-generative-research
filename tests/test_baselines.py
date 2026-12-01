"""Automated tests for Phase 3 baseline models."""

import numpy as np

from src.models.baselines import (
    MeanMedianBaseline,
    MultiOutputMLPBaseline,
    RandomForestBaseline,
)


def test_baseline_models_generate_shapes_and_finite() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(64, 12)).astype(np.float32)
    w_num = rng.normal(size=(64, 5)).astype(np.float32)
    w_bin = rng.integers(0, 2, size=(64, 3)).astype(np.float32)
    w = np.hstack([w_num, w_bin])

    mean_m = MeanMedianBaseline(w_num_dim=5, w_bin_dim=3, strategy="mean")
    mean_m.train(w)
    out_m = mean_m.generate(x[:10])
    assert out_m.shape == (10, 8)
    assert np.all(np.isfinite(out_m))

    rf_m = RandomForestBaseline(w_num_dim=5, w_bin_dim=3, n_estimators=5, max_depth=4, n_jobs=1)
    rf_m.train((x, w))
    out_rf = rf_m.generate(x[:10])
    assert out_rf.shape == (10, 8)
    assert np.all(np.isfinite(out_rf))

    from src.data.dataset import create_train_val_loaders

    tl, vl, _, _ = create_train_val_loaders(x, w, validation_split=0.2, batch_size=16)
    mlp_m = MultiOutputMLPBaseline(x_dim=12, w_num_dim=5, w_bin_dim=3, hidden_dims=[16], epochs=2)
    mlp_m.train(tl, vl)
    out_mlp = mlp_m.generate(x[:10])
    assert out_mlp.shape == (10, 8)
    assert np.all(np.isfinite(out_mlp))
