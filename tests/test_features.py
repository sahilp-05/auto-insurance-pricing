import pandas as pd

from claims_pricing.features import glm_frame, vehicle_power_band


def _policies(**overrides):
    base = {"DrivAge": [18, 25, 45, 80], "VehAge": [0, 2, 11, 30], "BonusMalus": [50, 55, 100, 200],
            "VehPower": [4, 7, 12, 15], "VehBrand": ["B1"] * 4, "VehGas": ["Regular"] * 4,
            "Area": ["A", "B", "C", "D"], "Region": ["R11"] * 4, "Density": [0, 1, 100, 27000]}
    base.update(overrides)
    return pd.DataFrame(base)


def test_bands_cover_edges():
    X = glm_frame(_policies())
    assert X["DriverAge"].tolist() == ["18-20", "21-25", "41-50", "71+"]
    assert X["VehicleAge"].tolist() == ["0", "1-2", "11-15", "16+"]
    assert X["BonusMalus"].tolist() == ["50", "51-60", "91-100", "121+"]
    assert not X.isna().any().any()


def test_vehicle_power_is_capped():
    assert vehicle_power_band(pd.Series([3, 4, 11, 12, 15])).tolist() == ["4", "4", "11", "12+", "12+"]


def test_density_floor_avoids_log_zero():
    X = glm_frame(_policies())
    assert X["LogDensity"].iloc[0] == 0.0
