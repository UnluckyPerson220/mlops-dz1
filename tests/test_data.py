import io

import pandas as pd
import pytest

from src.data import read_listings_csv, split_by_listing_id, split_summary
from src.schema import FEATURES, LISTING_ID, TARGET
from conftest import make_listings_frame


class FakeBody:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return self.payload


class FakeS3Client:
    def __init__(self, payload):
        self.payload = payload

    def get_object(self, Bucket, Key):
        return {"Body": FakeBody(self.payload)}


def set_s3_env(monkeypatch, key="prepared/listings.csv"):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("S3_BUCKET", "mlops26-course-bucket")
    monkeypatch.setenv("S3_KEY", key)
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")


def test_read_listings_csv_from_mocked_s3(monkeypatch, listings_frame):
    set_s3_env(monkeypatch)
    buffer = io.BytesIO()
    listings_frame.to_csv(buffer, index=False)
    payload = buffer.getvalue()
    monkeypatch.setattr(
        "src.data.boto3.client",
        lambda *args, **kwargs: FakeS3Client(payload),
    )
    frame = read_listings_csv()
    assert len(frame) == len(listings_frame)
    assert LISTING_ID in frame.columns
    assert TARGET in frame.columns
    for column in FEATURES:
        assert column in frame.columns


def test_read_listings_csv_rejects_train_key(monkeypatch):
    set_s3_env(monkeypatch, key="prepared/train.csv")
    with pytest.raises(RuntimeError):
        read_listings_csv()


def test_split_by_listing_id_keeps_rows_and_ids(listings_frame):
    train_frame, test_frame = split_by_listing_id(
        listings_frame,
        test_size=0.2,
        random_state=42,
    )
    summary = split_summary(listings_frame, train_frame, test_frame)
    assert summary["id_overlap"] == 0
    assert summary["rows_kept"] is True
    assert len(train_frame) + len(test_frame) == len(listings_frame)
    train_ids = set(train_frame[LISTING_ID])
    test_ids = set(test_frame[LISTING_ID])
    assert train_ids.isdisjoint(test_ids)
    for listing_id in listings_frame[LISTING_ID].unique():
        rows = listings_frame[listings_frame[LISTING_ID] == listing_id]
        in_train = listing_id in train_ids
        in_test = listing_id in test_ids
        assert in_train != in_test
        if in_train:
            assert len(train_frame[train_frame[LISTING_ID] == listing_id]) == len(rows)
        else:
            assert len(test_frame[test_frame[LISTING_ID] == listing_id]) == len(rows)


def test_prepared_frame_has_missing_numeric_values(listings_frame):
    assert listings_frame["bathrooms"].isna().any()
    prepared = listings_frame[[LISTING_ID, TARGET, *FEATURES]].copy()
    assert list(prepared.columns) == [LISTING_ID, TARGET, *FEATURES]
    assert pd.api.types.is_numeric_dtype(prepared[TARGET])
