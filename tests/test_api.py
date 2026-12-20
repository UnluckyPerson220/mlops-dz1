import json
import pickle
from pathlib import Path

from fastapi.testclient import TestClient

from src.data import split_by_listing_id
from src.pipeline import build_pipeline
from src.schema import FEATURES, TARGET


def save_small_model(listings_frame, model_path):
    train_frame, _ = split_by_listing_id(listings_frame, test_size=0.2, random_state=42)
    pipeline = build_pipeline(
        learning_rate=0.1,
        max_iter=20,
        max_depth=3,
        min_samples_leaf=2,
    )
    pipeline.fit(train_frame[FEATURES], train_frame[TARGET])
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)


def test_predict_endpoint_returns_price(listings_frame, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    save_small_model(listings_frame, model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    import api

    payload = json.loads(
        Path("examples/request.json").read_text(encoding="utf-8")
    )
    with TestClient(api.app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "predicted_price" in body
    assert isinstance(body["predicted_price"], float)
    assert body["predicted_price"] >= 0
