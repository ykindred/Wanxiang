"""用相同的十二个场站日比较方法。更换训练截止日，重复四轮。"""
from pathlib import Path

import numpy as np
import pandas as pd

import baseline
import paired
import solution
from run import load

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"
DATES = ["2025-04-01", "2025-07-01", "2025-10-01", "2025-11-30"]


def evaluate(data, cutoff):
    train = data[data.time < cutoff]
    old, dual, model = baseline.fit(train), paired.fit(train), solution.fit(train)
    period = data[(data.time >= cutoff) & (data.time < cutoff + pd.Timedelta(days=32))]
    for site, station in period.groupby("site"):
        for start in range(0, len(station), 8 * 96):
            sample = station.iloc[start:start + 8 * 96]
            h, day = sample.iloc[:-96], sample.iloc[-96:]
            f = day.iloc[:, :5]
            library = np.vstack([model[site], solution.day_library(h)])
            forecasts = {
                "yesterday": h.power_mw.to_numpy()[-96:],
                "baseline": baseline.predict(old, h, f),
                "dual": paired.predict(dual, h, f),
                "no_shape": solution.estimate(library, f, use_shape=False),
                "no_recent": solution.estimate(model[site], f),
                "k20": solution.estimate(library, f, k=20),
                "analog": solution.predict(model, h, f),
            }
            actual = day.power_mw.to_numpy()
            capacity = f.capacity_mw.to_numpy()
            errors = {k: 100 * np.mean(abs(p - actual) / capacity)
                      for k, p in forecasts.items()}
            yield dict(cutoff=cutoff.date(), site=site, day=f.time.iloc[0].date(), **errors)


if __name__ == "__main__":
    data = load(HERE / "train.csv")
    results = pd.DataFrame(row for date in DATES
                           for row in evaluate(data, pd.Timestamp(date)))
    OUT.mkdir(exist_ok=True)
    results.to_csv(OUT / "q3_cases.csv", index=False)
    metrics = list(results.columns[3:])
    # 每站每轮四天，每天 96 点，先按站再按轮等权平均。
    sites = results.groupby(["cutoff", "site"])[metrics].mean()
    scores = sites.groupby("cutoff").mean()
    sites.to_csv(OUT / "q3_sites.csv")
    scores.to_csv(OUT / "q3_scores.csv")
    print("各轮 nMAE（%）\n", scores.round(4).to_string())
    print("四轮平均\n", scores.mean().round(4).to_string())
    print("年末分站 nMAE（%）\n", sites.loc[pd.Timestamp(DATES[-1]).date()].round(4).to_string())
