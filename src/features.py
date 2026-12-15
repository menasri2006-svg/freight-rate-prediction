"""Feature engineering.

Every feature is computable from *inputs only* and identically for train, validation and the
December chart rows (which only carry pickup, delivery, distance, equipment, weight, date).

Two lookup tables are learned from input rows (never from labels):
* city coordinate table  -> lets the December rows (no lat/lon columns) get coordinates.
* market calendar        -> date -> mean market_index across all loads on that date.
  EDA showed market_index = daily market level + independent per-load noise (within-day sd 0.025
  vs between-day sd 0.17, and the within-day deviation is uncorrelated with rates), so the daily
  mean is a cleaner signal, fills the ~0.8% missing values, and gives the December chart rows
  (which have no market_index column) the market level for their date.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import EQUIPMENT_LEVELS

EPOCH = pd.Timestamp("2025-01-01")

BASE_FEATURES = [
    "distance", "log_distance", "haversine", "circuity",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon", "bearing_sin", "bearing_cos",
    "equipment_code", "weight", "weight_missing",
    "market_index", "dow", "days_to_quarter_end", "days_to_month_end",
]
OPTIONAL_FEATURES = ["quote_signal", "mi_day", "t_days", "pickup_code", "delivery_code"]


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


@dataclass
class FeatureBuilder:
    city_coords: dict = field(default_factory=dict)
    market_calendar: dict = field(default_factory=dict)
    city_levels: list = field(default_factory=list)

    # ---- fitting of lookup tables (inputs only) -------------------------------------------
    def fit(self, input_frames: list[pd.DataFrame], category_frame: pd.DataFrame | None = None) -> "FeatureBuilder":
        coords = []
        for f in input_frames:
            for side in ("pickup", "delivery"):
                if f"{side}_lat" in f:
                    coords.append(f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        ctab = pd.concat(coords).drop_duplicates()
        if ctab["city"].duplicated().any():
            raise ValueError("a city appears with more than one coordinate pair")
        self.city_coords = {r.city: (r.lat, r.lon) for r in ctab.itertuples()}

        mi = pd.concat([f[["date", "market_index"]] for f in input_frames if "market_index" in f])
        mi["date"] = pd.to_datetime(mi["date"])
        self.market_calendar = mi.groupby("date")["market_index"].mean().to_dict()

        cats = category_frame if category_frame is not None else input_frames[0]
        self.city_levels = sorted(set(cats["pickup"]) | set(cats["delivery"]))
        return self

    # ---- transformation --------------------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["date"] = pd.to_datetime(d["date"])
        for side in ("pickup", "delivery"):
            if f"{side}_lat" not in d:
                missing = set(d[side]) - set(self.city_coords)
                if missing:
                    raise KeyError(f"no coordinates known for {missing}")
                d[f"{side}_lat"] = d[side].map(lambda c: self.city_coords[c][0])
                d[f"{side}_lon"] = d[side].map(lambda c: self.city_coords[c][1])

        X = pd.DataFrame(index=d.index)
        X["distance"] = d["distance"].astype(float)
        X["log_distance"] = np.log(X["distance"])
        for c in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
            X[c] = d[c].astype(float)
        X["haversine"] = haversine_miles(X.pickup_lat, X.pickup_lon, X.delivery_lat, X.delivery_lon)
        X["circuity"] = X["distance"] / np.maximum(X["haversine"], 1.0)
        X["dlat"] = X.delivery_lat - X.pickup_lat
        X["dlon"] = X.delivery_lon - X.pickup_lon
        ang = np.arctan2(X.dlat, X.dlon)
        X["bearing_sin"], X["bearing_cos"] = np.sin(ang), np.cos(ang)

        X["equipment_code"] = d["equipment"].map({e: i for i, e in enumerate(EQUIPMENT_LEVELS)}).astype(int)
        w = pd.to_numeric(d["weight"], errors="coerce").abs()
        X["weight"] = w
        X["weight_missing"] = w.isna().astype(int)

        mi_day = d["date"].map(self.market_calendar)
        if mi_day.isna().any():
            raise KeyError(f"market calendar has no entry for {sorted(d.loc[mi_day.isna(), 'date'].unique())[:5]}")
        X["mi_day"] = mi_day.astype(float)
        # Load-level index (CV-preferred). Missing values and December rows (no column) get the
        # date-level mean, i.e. the expected market index for that date.
        X["market_index"] = d["market_index"].fillna(mi_day) if "market_index" in d else mi_day
        X["quote_signal"] = d["quote_signal"] if "quote_signal" in d else np.nan

        X["dow"] = d["date"].dt.dayofweek
        q_end = d["date"].dt.to_period("Q").dt.end_time.dt.normalize()
        m_end = d["date"].dt.to_period("M").dt.end_time.dt.normalize()
        X["days_to_quarter_end"] = (q_end - d["date"]).dt.days
        X["days_to_month_end"] = (m_end - d["date"]).dt.days
        X["t_days"] = (d["date"] - EPOCH).dt.days.astype(float)

        lvl = {c: i for i, c in enumerate(self.city_levels)}
        X["pickup_code"] = d["pickup"].map(lvl).astype(float)   # unseen city -> NaN
        X["delivery_code"] = d["delivery"].map(lvl).astype(float)
        return X
