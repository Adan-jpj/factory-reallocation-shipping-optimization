from src.data import load_orders
from src.config import PRODUCT_TO_FACTORY, FEATURES, TARGET

def test_dataset_loads_and_mapping_is_complete():
    df = load_orders()
    assert len(df) > 0
    assert df["origin_factory"].notna().all()
    assert set(df["Product Name"].unique()).issubset(set(PRODUCT_TO_FACTORY))

def test_lead_time_is_derived_from_source_dates():
    df = load_orders()
    expected = (df["Ship Date"] - df["Order Date"]).dt.days
    assert (df[TARGET] == expected).all()

def test_model_features_are_available():
    df = load_orders()
    assert all(col in df.columns for col in FEATURES)
