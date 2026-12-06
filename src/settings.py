import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]

S3_VARIABLES = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "S3_BUCKET",
    "S3_KEY",
    "S3_ENDPOINT_URL",
    "AWS_DEFAULT_REGION",
)


def load_env_file():
    load_dotenv(ROOT / ".env")


def require_s3_settings():
    load_env_file()
    missing = [name for name in S3_VARIABLES if not os.environ.get(name)]
    if missing:
        names = ", ".join(missing)
        raise RuntimeError(
            "Не заданы переменные окружения: "
            + names
            + ". Заполните файл .env по образцу .env.example."
        )
    return {
        "aws_access_key_id": os.environ["AWS_ACCESS_KEY_ID"],
        "aws_secret_access_key": os.environ["AWS_SECRET_ACCESS_KEY"],
        "bucket": os.environ["S3_BUCKET"],
        "key": os.environ["S3_KEY"],
        "endpoint_url": os.environ["S3_ENDPOINT_URL"],
        "region_name": os.environ["AWS_DEFAULT_REGION"],
    }


def get_model_path():
    load_env_file()
    configured = os.environ.get("MODEL_PATH")
    if configured:
        return Path(configured)
    return ROOT / "artifacts" / "model.pkl"
