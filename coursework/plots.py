"""从逐点预测结果绘制实验报告中的三幅图。先运行 pvod.py。"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RAW, OUT = HERE / "outputs" / "pvod", HERE / "figures"
sys.path.insert(0, str(HERE / "q3"))
import solution
import baseline

OUT.mkdir(exist_ok=True)
mpl.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC",
                                        "PingFang SC", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 11.5,
                     "text.color": "#263f49", "axes.labelcolor": "#263f49",
                     "xtick.color": "#415664", "ytick.color": "#415664"})
ink, red, teal, violet = "#153B51", "#C45C39", "#008676", "#8168A9"


def curve(ax, y, label, color, style="-"):
    ax.plot(np.arange(len(y)), y, label=label, color=color, ls=style, lw=2.05)


def axes(ax, labels, unit, name=None):
    ax.set_xlim(0, 95)
    ax.set_ylim(bottom=0)
    ax.set_xticks(labels[0], labels[1])
    ax.set_ylabel(unit, labelpad=8)
    ax.grid(axis="y", color="#D9E2E5", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#C4CED3")
    ax.tick_params(axis="both", length=0, pad=5)
    if name:
        ax.set_title(name, loc="left", fontsize=13, fontweight="bold", pad=10, color=ink)


def save(fig, file):
    fig.savefig(OUT / file, dpi=210, bbox_inches="tight", pad_inches=.09)
    plt.close(fig)


def pvod():
    labels = [1, 13, 25, 37, 49, 61, 73, 85, 95]
    for example in ["typical", "difficult"]:
        d = pd.read_csv(RAW / f"{example}.csv", parse_dates=["ds"])
        tick = labels, d.ds.dt.strftime("%H:%M").iloc[labels]
        simple = example == "typical"
        fig, ax = plt.subplots(figsize=(9.5, 3.65))
        curve(ax, d.y, "实测功率", ink)
        curve(ax, d.SeasonalNaive, "沿用昨日功率", red, "--")
        curve(ax, d.AutoRidge, "AutoRidge", violet, "-.")
        if not simple:
            curve(ax, d.IrradianceRidge, "辐照度回归", teal)
        axes(ax, tick, "功率（原始单位）")
        ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(.5, 1.01), frameon=False)
        save(fig, f"{example}.png")


def simulated():
    d = pd.read_csv(HERE / "q3" / "train.csv", parse_dates=["time"])
    tr = d[d.time < "2025-11-30"]
    models, old = solution.fit(tr), baseline.fit(tr)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.45), sharey=True)
    for ax, day in zip(axs, [7, 31]):
        date = pd.Timestamp(2025, 12, day)
        left = date - pd.Timedelta(days=7)
        sample = d[(d.site == "B") & (d.time >= left) & (d.time < date + pd.Timedelta(days=1))]
        h, truth = sample.iloc[:-96], sample.iloc[-96:]
        f = truth.iloc[:, :5]
        curve(ax, truth.power_mw, "实测功率", ink)
        curve(ax, baseline.predict(old, h, f), "原版回归", red, "--")
        curve(ax, solution.predict(models, h, f), "相似日法", teal, "-.")
        axes(ax, ([0, 24, 48, 72, 95], ["0时", "6时", "12时", "18时", "23:45"]),
             "功率（MW）" if day == 7 else "", f"12 月 {day} 日")
    axs[0].set_ylim(0, 9.6)
    fig.legend(*axs[0].get_legend_handles_labels(), bbox_to_anchor=(.5, 1.19),
               loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(wspace=.12)
    save(fig, "station_b.png")


if __name__ == "__main__":
    pvod()
    simulated()
