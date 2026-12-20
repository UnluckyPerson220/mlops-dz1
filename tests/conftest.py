import pandas as pd
import pytest

from src.schema import LISTING_ID, TARGET


def make_listings_frame(n_ids=30, snapshots=("2026-03-21", "2026-09-17")):
    rows = []
    neighbourhoods = ["Camden", "Westminster", "Kensington and Chelsea"]
    property_types = ["Entire rental unit", "Private room in rental unit"]
    room_types = ["Entire home/apt", "Private room"]
    for listing_id in range(1, n_ids + 1):
        for snapshot_date in snapshots:
            rows.append(
                {
                    LISTING_ID: listing_id,
                    "snapshot_date": snapshot_date,
                    "latitude": 51.50 + listing_id * 0.001,
                    "longitude": -0.12 - listing_id * 0.001,
                    "accommodates": 2 + (listing_id % 4),
                    "bathrooms": 1.0 if listing_id % 5 else None,
                    "bedrooms": 1.0 if listing_id % 7 else None,
                    "beds": 1.0 if listing_id % 6 else None,
                    "minimum_nights": 2.0 if listing_id % 4 else None,
                    "neighbourhood_cleansed": neighbourhoods[listing_id % 3],
                    "property_type": property_types[listing_id % 2],
                    "room_type": room_types[listing_id % 2],
                    TARGET: 80.0 + listing_id * 3 + (10 if snapshot_date.endswith("17") else 0),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def listings_frame():
    return make_listings_frame()
