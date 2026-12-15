"""Unseen-city stress test.

12.1% of validation.csv loads touch one of 8 cities that never occur in train_test.csv
(Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego). We simulate
this: remove every load touching 8 randomly chosen training cities from the training window,
then score the later window separately on loads that do / do not touch those cities.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .data import flag_label_outliers
from .evaluate import metrics
from .features import FeatureBuilder


def unseen_city_test(est_factories: dict, train, valid_inputs, eval_outlier, n_cities=8, seeds=(0, 1, 2),
                     tr_end="2025-07-01", va_start="2025-07-01", va_end="2025-09-01"):
    rows = []
    cities = sorted(set(train.pickup) | set(train.delivery))
    for seed in seeds:
        held = set(np.random.default_rng(seed).choice(cities, n_cities, replace=False))
        touches = train.pickup.isin(held) | train.delivery.isin(held)
        tr = train[(train.date < tr_end) & ~touches]
        va = train[(train.date >= va_start) & (train.date < va_end)]
        fb = FeatureBuilder().fit([train.drop(columns=[config.TARGET]), valid_inputs], category_frame=tr)
        tr = tr[~flag_label_outliers(tr)]
        Xtr, Xva = fb.transform(tr), fb.transform(va)
        clean = ~eval_outlier.loc[va.index].to_numpy()
        unseen = (va.pickup.isin(held) | va.delivery.isin(held)).to_numpy()
        for name, fac in est_factories.items():
            pred = np.exp(fac().fit(Xtr, np.log(tr[config.TARGET].to_numpy())).predict(Xva))
            y = va[config.TARGET].to_numpy()
            for label, mask in (("seen cities", clean & ~unseen), ("unseen city", clean & unseen)):
                m = metrics(y[mask], pred[mask])
                rows.append({"seed": seed, "model": name, "subset": label, "n": int(mask.sum()),
                             "MAE": m["MAE"], "MAPE_%": m["MAPE_%"], "Bias_%": m["Bias_%"]})
    return pd.DataFrame(rows)
