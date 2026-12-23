"""第三题：找同一场站预报曲线最相近的十天，用它们校准次日功率。"""
import numpy as np


def daily_features(frame):
    """每行代表一天。亮度衡量日照强弱，起伏衡量预报曲线转折的多少。"""
    g = frame.nwp_ghi.to_numpy().reshape(-1, 96) / 1000
    hours = (g > 0).sum(axis=1) / 4
    brightness = g.sum(axis=1) / (4 * hours) * (12 / hours)
    roughness = np.abs(np.diff(g, n=2, axis=1)).sum(axis=1) / g.sum(axis=1)
    return brightness, np.log(roughness)


def day_library(frame):
    brightness, log_roughness = daily_features(frame)
    power = (frame.power_mw / frame.capacity_mw).to_numpy().reshape(-1, 96)
    g = frame.nwp_ghi.to_numpy().reshape(-1, 96) / 1000
    factor = power.sum(axis=1) / g.sum(axis=1)
    return np.column_stack([brightness, log_roughness, factor])


def fit(train):
    return {site: day_library(df.sort_values("time"))
            for site, df in train.groupby("site")}


def estimate(library, forecast, use_shape=True, k=10):
    brightness, log_roughness = daily_features(forecast)
    distance = np.abs(library[:, 0] - brightness[0]) / 0.1
    if use_shape:
        distance += np.abs(library[:, 1] - log_roughness[0])
    nearest = np.argsort(distance)[:k]
    factor = np.median(library[nearest, 2])
    ratio = factor * forecast.nwp_ghi.to_numpy() / 1000
    return forecast.capacity_mw.to_numpy() * np.clip(ratio, 0, 1)


def predict(models, history, forecast):
    # 这七天只放入本次检索的临时数组，不改动原来的日库。
    site = forecast.site.iloc[0]
    library = np.vstack([models[site], day_library(history)])
    return estimate(library, forecast)
