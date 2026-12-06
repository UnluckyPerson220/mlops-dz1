import pickle
import sys

import numpy as np

from src.data import FEATURES, TARGET, read_listings_csv, split_by_listing_id, split_summary
from src.pipeline import build_pipeline, regression_metrics
from src.settings import get_model_path


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    frame = read_listings_csv()
    train_frame, test_frame = split_by_listing_id(frame, test_size=0.2, random_state=42)
    summary = split_summary(frame, train_frame, test_frame)
    if summary["id_overlap"] != 0 or not summary["rows_kept"]:
        raise RuntimeError("Деление по listing_id не выполнило условия задачи: " + str(summary))

    pipeline = build_pipeline()
    pipeline.fit(train_frame[FEATURES], train_frame[TARGET])
    predictions = pipeline.predict(test_frame[FEATURES])
    metrics = regression_metrics(test_frame[TARGET], predictions)
    baseline = regression_metrics(
        test_frame[TARGET],
        np.full(len(test_frame), float(train_frame[TARGET].median())),
    )

    model_path = get_model_path()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    print("Чтение: S3, объект prepared/listings.csv")
    print(
        "Строк всего {rows_total}. Train: {rows_train} строк, {ids_train} listing_id. "
        "Test: {rows_test} строк, {ids_test} listing_id.".format(**summary)
    )
    print("Пересечение listing_id:", summary["id_overlap"])
    print("Все строки сохранены:", summary["rows_kept"])
    print("Шаги Pipeline:", ", ".join(pipeline.named_steps))
    print(
        "База (медиана train): "
        f"MAE={baseline['mae']:.2f}, MedAE={baseline['median_ae']:.2f}, "
        f"RMSE={baseline['rmse']:.2f}, R2={baseline['r2']:.3f}"
    )
    print(
        "Модель: "
        f"MAE={metrics['mae']:.2f}, MedAE={metrics['median_ae']:.2f}, "
        f"RMSE={metrics['rmse']:.2f}, R2={metrics['r2']:.3f}"
    )
    print("Модель сохранена:", model_path)


if __name__ == "__main__":
    main()
