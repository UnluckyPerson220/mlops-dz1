import pickle

import numpy as np

from src.data import split_by_listing_id
from src.pipeline import build_pipeline
from src.schema import FEATURES, TARGET


def fit_small_pipeline(listings_frame):
    train_frame, test_frame = split_by_listing_id(
        listings_frame,
        test_size=0.2,
        random_state=42,
    )
    pipeline = build_pipeline(
        learning_rate=0.1,
        max_iter=20,
        max_depth=3,
        min_samples_leaf=2,
    )
    pipeline.fit(train_frame[FEATURES], train_frame[TARGET])
    return pipeline, train_frame, test_frame


def test_pipeline_predicts_one_value_per_row(listings_frame):
    pipeline, _, test_frame = fit_small_pipeline(listings_frame)
    predictions = pipeline.predict(test_frame[FEATURES])
    assert len(predictions) == len(test_frame)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_pipeline_handles_missing_values(listings_frame):
    pipeline, _, test_frame = fit_small_pipeline(listings_frame)
    sample = test_frame[FEATURES].head(5).copy()
    sample.loc[sample.index[0], "bathrooms"] = None
    sample.loc[sample.index[1], "neighbourhood_cleansed"] = None
    predictions = pipeline.predict(sample)
    assert len(predictions) == 5
    assert np.isfinite(predictions).all()


def test_pickle_save_and_load_keeps_predictions(listings_frame, tmp_path):
    pipeline, _, test_frame = fit_small_pipeline(listings_frame)
    before = pipeline.predict(test_frame[FEATURES])
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)
    with model_path.open("rb") as file:
        loaded = pickle.load(file)
    after = loaded.predict(test_frame[FEATURES])
    np.testing.assert_allclose(before, after)
