"""Location of the versioned HCU price files shared by all layout estimators."""

from pathlib import Path

PRICE_DIRECTORY = Path(__file__).parents[2] / "layout_prices"


def price_path(name):
    return PRICE_DIRECTORY / name
