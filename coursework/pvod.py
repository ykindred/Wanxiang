"""第一、二题。先调用明月·万象的原始路线 B，再对齐各方法的滚动预测结果。"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
RAW = HERE / "outputs" / "pvod"
MODELS = ["SeasonalNaive", "AutoRidge", "IrradianceRidge"]


def run_project(package):
    env = dict(os.environ, PYTHONPATH=str(package), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    command = [sys.executable, "examples/pvod_models_pipeline.py",
               "dataset/PVOD/station00.csv", "--models", *MODELS[:2],
               "--h", "96", "--step", "96", "--season-length", "96",
               "--num-samples", "3", "--top-k", "2", "--plot", "--output", str(RAW)]
    subprocess.run(command, env=env, cwd=package, check=True)


def aligned(frame, part):
    if part == "validation":
        raw = pd.concat(pd.read_csv(RAW / f"validation_{m}.csv") for m in MODELS[:2])
    else:
        raw = pd.read_csv(RAW / "test_comparison_forecasts.csv")
    pred = raw.pivot(index=["origin", "ds", "lead"], columns="model", values="y_pred")
    pred = pred[MODELS[:2]].reset_index()
    pred["ds"] = pd.to_datetime(pred.ds)
    # 每一阶段只在第一个预测起点之前拟合一次，接着整段固定系数。
    train = frame[frame.ds < pred.ds.min()]
    x = train.nwp_globalirrad.to_numpy() / 1000
    beta = x @ train.y.to_numpy() / (x @ x + 1)
    data = pred.merge(frame, on="ds", validate="one_to_one")
    data["IrradianceRidge"] = beta * data.nwp_globalirrad / 1000
    data["change"] = (data.nwp_globalirrad - data.previous_nwp).abs()
    data["part"] = part
    return data, beta


def summarize(data, group):
    for method in MODELS:
        error = (data[method] - data.y).to_numpy()
        yield dict(group=group, method=method, windows=data.origin.nunique(),
                   points=len(error), mae=np.abs(error).mean(),
                   rmse=np.sqrt((error**2).mean()))


def analyze(package):
    sys.path.insert(0, str(package))
    from examples.pvod_split_pipeline import load_station

    frame = load_station(package / "dataset/PVOD/station00.csv")
    frame["previous_nwp"] = frame.nwp_globalirrad.shift(96)
    frame["previous_lmd"] = frame.lmd_totalirrad.shift(96)
    val, bv = aligned(frame, "validation")
    test, bt = aligned(frame, "test")
    # 比较两天同一时刻的预报。阈值只从验证集确定。
    threshold = val.groupby("origin").change.mean().median()
    change = test.groupby("origin").change.transform("mean")
    test["scenario"] = np.where(change <= threshold, "stable", "changed")
    summary = [*summarize(val, "validation"), *summarize(test, "test")]
    for scenario, part in test.groupby("scenario"):
        summary.extend(summarize(part, scenario))
    scores = pd.DataFrame(summary)
    print(scores.round(5).to_string(index=False))
    OUT.mkdir(exist_ok=True)
    scores.to_csv(OUT / "pvod_scores.csv", index=False)
    test.to_csv(RAW / "aligned_test.csv", index=False)

    rows = []
    for origin, part in test.groupby("origin"):
        row = dict(origin=origin, scenario=part.scenario.iloc[0], change=part.change.mean())
        for item in summarize(part, "test"):
            row[item["method"]] = item["mae"]
        rows.append(row)
    windows = pd.DataFrame(rows)
    windows.to_csv(OUT / "pvod_windows.csv", index=False)
    # 用接近中位数的窗口展示一般表现，再选沿用昨日功率误差最大的窗口。
    typical = (windows.AutoRidge - windows.AutoRidge.median()).abs().idxmin()
    difficult = windows.SeasonalNaive.idxmax()
    details = json.loads((RAW / "selection.json").read_text(encoding="utf8"))
    record = dict(boundaries=details["boundaries"], inner_windows=details["inner_n_windows"],
                  beta_validation=bv, beta_test=bt, threshold=threshold)
    for label, index in [("typical", typical), ("difficult", difficult)]:
        selected = test[test.origin == windows.origin[index]]
        record[label] = windows.iloc[index].to_dict()
        selected.to_csv(RAW / f"{label}.csv", index=False)
    print(record)
    (OUT / "pvod_setup.json").write_text(json.dumps(record, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    repo = HERE / "Wanxiang" if (HERE / "Wanxiang").is_dir() else HERE.parent
    parser.add_argument("--repo", type=Path, default=repo, help="Wanxiang 仓库根目录")
    parser.add_argument("--reuse", action="store_true", help="直接分析上次路线 B 的输出")
    args = parser.parse_args()
    package = args.repo.resolve() / "packages" / "energy-expert"
    if not args.reuse:
        run_project(package)
    analyze(package)

