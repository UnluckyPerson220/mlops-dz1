import io

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from sklearn.model_selection import train_test_split

from src.schema import EXPECTED_S3_KEY, FEATURES, LISTING_ID, TARGET
from src.settings import require_s3_settings


def read_listings_csv():
    settings = require_s3_settings()
    if settings["key"] != EXPECTED_S3_KEY:
        raise RuntimeError(
            "S3_KEY должен быть prepared/listings.csv. "
            "Файл prepared/train.csv не используется."
        )

    client = boto3.client(
        "s3",
        endpoint_url=settings["endpoint_url"],
        aws_access_key_id=settings["aws_access_key_id"],
        aws_secret_access_key=settings["aws_secret_access_key"],
        region_name=settings["region_name"],
    )
    try:
        response = client.get_object(Bucket=settings["bucket"], Key=settings["key"])
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(
            "Не удалось прочитать CSV из S3. Проверьте AWS_ACCESS_KEY_ID, "
            "AWS_SECRET_ACCESS_KEY, S3_BUCKET, S3_KEY, S3_ENDPOINT_URL "
            "и AWS_DEFAULT_REGION."
        ) from exc

    frame = pd.read_csv(io.BytesIO(response["Body"].read()))
    missing = [column for column in [LISTING_ID, TARGET, *FEATURES] if column not in frame.columns]
    if missing:
        raise RuntimeError("В CSV нет нужных колонок: " + ", ".join(missing))
    return frame


def split_by_listing_id(frame, test_size=0.2, random_state=42):
    unique_ids = frame[LISTING_ID].drop_duplicates()
    train_ids, test_ids = train_test_split(
        unique_ids,
        test_size=test_size,
        random_state=random_state,
    )
    train_id_set = set(train_ids)
    test_id_set = set(test_ids)
    overlap = train_id_set & test_id_set
    if overlap:
        raise RuntimeError("Пересечение listing_id train и test: " + str(len(overlap)))

    train_frame = frame[frame[LISTING_ID].isin(train_id_set)].reset_index(drop=True)
    test_frame = frame[frame[LISTING_ID].isin(test_id_set)].reset_index(drop=True)
    if len(train_frame) + len(test_frame) != len(frame):
        raise RuntimeError(
            "При делении потеряны строки: "
            f"train={len(train_frame)}, test={len(test_frame)}, всего={len(frame)}."
        )
    return train_frame, test_frame


def split_summary(frame, train_frame, test_frame):
    train_ids = set(train_frame[LISTING_ID])
    test_ids = set(test_frame[LISTING_ID])
    return {
        "rows_total": int(len(frame)),
        "rows_train": int(len(train_frame)),
        "rows_test": int(len(test_frame)),
        "ids_total": int(frame[LISTING_ID].nunique()),
        "ids_train": int(len(train_ids)),
        "ids_test": int(len(test_ids)),
        "id_overlap": int(len(train_ids & test_ids)),
        "rows_kept": bool(len(train_frame) + len(test_frame) == len(frame)),
    }
