TARGET = "price"
LISTING_ID = "listing_id"

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]

CATEGORICAL_FEATURES = [
    "snapshot_date",
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EXPECTED_S3_KEY = "prepared/listings.csv"
