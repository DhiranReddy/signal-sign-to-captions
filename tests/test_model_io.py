"""Seed-ensemble models survive the JSON round trip and average their members."""

from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.model_io import MLPEnsemble, load_model, save_model


def test_ensemble_round_trip_averages_members(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6))
    y = (X[:, 0] > 0).astype(int) + (X[:, 1] > 0)
    members = [
        make_pipeline(StandardScaler(), MLPClassifier((8,), max_iter=300, random_state=s)).fit(X, y)
        for s in range(3)
    ]
    ensemble = MLPEnsemble(members)

    path = save_model(tmp_path / "m.json", ensemble, ["a", "b", "c"], {"note": 1})
    loaded, meta = load_model(path)

    assert isinstance(loaded, MLPEnsemble) and len(loaded.members) == 3
    assert meta == {"note": 1}
    expected = np.mean([m.predict_proba(X) for m in members], axis=0)
    np.testing.assert_allclose(loaded.predict_proba(X), expected, atol=1e-6)
    assert list(loaded.classes_) == ["a", "b", "c"]

    # A single network still saves in the flat format older readers expect.
    single, _ = load_model(save_model(tmp_path / "s.json", members[0], ["a", "b", "c"], {}))
    np.testing.assert_allclose(single.predict_proba(X), members[0].predict_proba(X), atol=1e-6)
