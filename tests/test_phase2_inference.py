"""Verify class conditioning and the raw joint sampling contract for each architecture."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.feature_split import BINARY, RATES, W_FEATURES, X_FEATURES, build_default_feature_mapping, sha256, write_json
from src.data.preprocessing import ConditionalPreprocessor
from src.inference.predict import GENERATORS, LoadedModel, build_model, load_trained_model, predict
from src.training.train_all import constructor_config
from src.utils.config import load_yaml_config, resolve_path


@pytest.fixture(scope="module")
def inputs():
    rng = np.random.default_rng(5)
    x = pd.DataFrame({"duration": [0, 3, 1, 2], "protocol_type": ["tcp", "udp", "tcp", "icmp"],
                      "land": [0, 0, 0, 1], "wrong_fragment": [0, 0, 1, 2], "urgent": [0, 0, 0, 1]})
    w = pd.DataFrame({name: rng.integers(4, size=4) for name in W_FEATURES})
    for name in BINARY:
        w[name] %= 2
    for name in RATES:
        w[name] /= 100
    w["su_attempted"] %= 3
    prep = ConditionalPreprocessor(build_default_feature_mapping(), rate_features=RATES).fit(x, w)
    return x, prep


@pytest.mark.parametrize("name", GENERATORS)
def test_conditioning_and_raw_draws(name, inputs):
    x, prep = inputs
    models = load_yaml_config("configs/models.yaml")
    train = load_yaml_config("configs/training.yaml")
    cfg = constructor_config(name, prep, "lightweight", train["profiles"]["lightweight"], models, train, 4, True)
    model = build_model(name, cfg, torch.device("cpu"))
    same_x = pd.concat([x.head(1), x.head(1)], ignore_index=True)[X_FEATURES]
    c = prep.condition(same_x, np.array([0, 1]))
    assert np.array_equal(c[0, :-1], c[1, :-1]) and not np.array_equal(*c)
    if name == "vae":
        network = model.net.decoder[0]
    elif name in ("gan", "wgan"):
        network = model.G.net[0]
    else:
        network = model.denoiser.x_proj
    observed = []

    def capture(_, arguments):
        observed.append(arguments[0].detach().cpu().numpy())

    hook = network.register_forward_pre_hook(capture)
    loaded = LoadedModel(name, model, prep, {}, torch.device("cpu"))
    samples = predict(loaded, same_x, [0, 1], 6, seed=51)
    hook.remove()
    assert observed
    offset = c.shape[1] - 1
    assert np.array_equal(observed[0][:, offset], np.repeat([0, 1], 6))
    assert samples.shape == (2, 6, 32) and np.isfinite(samples).all() and (samples >= 0).all()
    assert np.array_equal(samples, predict(loaded, same_x, [0, 1], 6, seed=51))
    assert not np.array_equal(samples, predict(loaded, same_x, [0, 1], 6, seed=53))
    assert np.isin(samples[..., [W_FEATURES.index(name) for name in BINARY]], [0, 1]).all()
    rates = samples[..., [W_FEATURES.index(name) for name in RATES]]
    assert (rates <= 1).all() and np.allclose(rates * 100, np.rint(rates * 100))


def test_checkpoint_rejects_wrong_experiment_and_splits(tmp_path, inputs, monkeypatch):
    from src.data.feature_split import fingerprint
    from src.inference import predict as inference

    _, prep = inputs
    split = tmp_path / "split_01"
    artifact = split / "processed" / "preprocessor.joblib"
    prep.save(artifact)
    report = {"experiment": "phase2", "split_id": "split_01", "schema_fingerprint": fingerprint(prep.get_metadata()),
              "identity": "a", "preprocessor_hash": sha256(artifact),
              "partitions": {"train": {"row_id_fingerprint": "xyz"}}}
    write_json(split / "manifest.json", report)
    models = tmp_path / "models"
    model = models / "vae"
    model.mkdir(parents=True)
    (model / "best.pt").write_bytes(b"a historical artifact")
    monkeypatch.setattr(inference, "run_paths", lambda *_: (split, models, tmp_path))
    with pytest.raises(FileNotFoundError, match="Phase 2"):
        load_trained_model("vae", "split_01", "cpu")
    write_json(model / "run.json", {**report, "status": "trained", "model": "vae", "split_id": "split_02"})
    with pytest.raises(ValueError, match="Incompatible"):
        load_trained_model("vae", "split_01", "cpu")


def test_streamlit_sections_load():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(resolve_path("ui/app.py"), default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Estimating network measurements"
    app.button[0].click().run()
    assert app.sidebar.radio[0].value == "Actual vs generated W"
    if app.multiselect:
        assert app.selectbox[1].value == "count"
        app.button[0].click().run(timeout=60)
        assert not app.exception and len(app.get("plotly_chart")) == 1
        assert "Recorded value in range?" in app.dataframe[1].value.columns
    for section in ("Model comparison", "Calibration", "Interactive inference", "Actual vs generated W",
                    "Sampling and distributions"):
        app.sidebar.radio[0].set_value(section).run()
        assert not app.exception
        if section == "Interactive inference" and len(app.button):
            app.button[0].click().run(timeout=60)
            assert not app.exception and len(app.dataframe) == 2
            assert "Recorded value" not in app.dataframe[0].value.columns
        if section == "Sampling and distributions" and len(app.button):
            app.button[0].click().run(timeout=60)
            assert not app.exception and len(app.get("plotly_chart")) == 2
