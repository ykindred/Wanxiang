"""第三题：用历史实测天气和历史预报分别拟合功率，次日取两路预测的平均。"""
import numpy as np


def features(frame, source):
    """三列依次描述日照强度、弯曲程度以及温度对转换效率的影响。"""
    g = frame[source + "_ghi"].to_numpy() / 1000
    t = (frame[source + "_temp"].to_numpy() - 25) / 20
    return np.column_stack([g, g * g, g * t])


def relative_power(frame):
    return (frame.power_mw / frame.capacity_mw).to_numpy()


def fit(train):
    """每站分别拟合两组岭回归系数。"""
    models = {}
    for site, data in train.groupby("site"):
        y = relative_power(data)
        models[site] = {}
        for source in ("lmd", "nwp"):
            x = features(data, source)
            models[site][source] = np.linalg.solve(x.T @ x + 0.05 * np.eye(3), x.T @ y)
    return models


def components(models, history, forecast):
    """用过去七天实测功率校准第一路。每个样本单独算一次比例。"""
    weights = models[forecast.site.iloc[0]]
    u = features(history, "lmd") @ weights["lmd"]
    y = relative_power(history)
    scale = (u @ y + 1) / (u @ u + 1)

    # 次日两路都只能用天气预报。各列按时间顺序一次算完 96 个点。
    x = features(forecast, "nwp")
    measured = x @ weights["lmd"]
    direct = x @ weights["nwp"]
    return measured, direct, scale


def predict(models, history, forecast):
    measured, direct, scale = components(models, history, forecast)
    ratio = (scale * measured + direct) / 2
    return forecast.capacity_mw.to_numpy() * np.clip(ratio, 0, 1)

