# 次日光伏功率预测与误差分析

《随机过程》期末作业，蓝浩（2452057）。本项目的 [个人 Fork](https://github.com/ykindred/Wanxiang) 保留了明月·万象的原始路线 B。

[实验报告 PDF](实验报告.pdf)　[实验报告 Markdown](实验报告.md)　[课堂汇报](课堂汇报.pptx)　[第三题算法](q3/solution.py)

## 第三题单独运行

使用教师发放的 `Wanxiang_PV_Student.zip`。在 GitHub 下载版中，将压缩包里的 `train.csv` 放在 `q3/run.py` 旁边，保留本目录的 `solution.py`。第三题只依赖 NumPy 和 pandas，使用 CPU，可离线训练和预测。

```bash
cd q3
python -m pip install -r requirements.txt
python run.py
python evaluate.py
cd ..
```

原始 `run.py` 保持不变。原版预测程序另存为 `baseline.py`，由 `evaluate.py` 在相同样本上调用。`paired.py` 是实验中试过的两路回归方法。提交评分的程序是 `solution.py`，只通过参数读取数据。

| 方法 | 教师默认划分的本地 nMAE |
|---|---:|
| 沿用昨日功率（SeasonalNaive） | 2.4727% |
| 学生包原版回归（baseline.py） | 1.8383% |
| 相似日法（solution.py） | 1.7100% |

`run.py` 打印第一行和第三行的指标。`evaluate.py` 会按 4 月 1 日、7 月 1 日、10 月 1 日、11 月 30 日四个起点做前推验证，重建分日、分站和分轮结果，同时比较去掉曲线起伏、去掉最近七天和增加相似日数量后的误差。

教师离线预测时，在 `q3` 下运行 `python run.py cases predictions.csv`。其中 `cases` 是教师提供的输入目录，内含按 `case_id` 区分样本的 `history.csv` 和 `forecast.csv`。每个样本有 672 行历史和 96 行次日预报。程序一次返回 96 个按时刻排列的 MW 数值。每次调用只临时合并当前样本的历史，训练好的日库保持不变。

## 复现全部实验

实测环境为 Windows 64 位、Python 3.11.5。建议在 Python 3.11 虚拟环境中使用 `python -m pip install -r requirements.txt`。根目录的依赖表由本次运行的独立环境导出，含绘图与路线 B 所需的包。主要版本为 NumPy 1.26.4、pandas 2.2.3、SciPy 1.15.3、scikit-learn 1.6.1、mlforecast 1.0.2、statsforecast 2.0.2、Optuna 4.5.0、Matplotlib 3.10.6 和 PyArrow 19.0.1。中文图表依次选用微软雅黑、Noto Sans CJK SC、苹方或黑体。

从 GitHub 克隆后，先在仓库根目录执行 `cd coursework`，按上节放好课程数据。本地压缩包可直接在本说明所在目录执行以下命令。

```bash
python -m pip install -r requirements.txt
python pvod.py
python q3/evaluate.py
python plots.py
cd q3
python run.py
```

上游数据位于仓库的 `packages/energy-expert/dataset/PVOD/station00.csv`。第三题的训练数据只保留在本地包。

### 路线 B 的运行细节

上游版本为 [065315cc5542dcdc6963332a47c5f21e691dbae8](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8/packages/energy-expert)。`pvod.py` 设置模块搜索路径，进入 `packages/energy-expert`，然后调用原始的 `examples/pvod_models_pipeline.py`。下面是脚本传给项目的参数。单独运行示例时，需把当前 energy-expert 目录加入 PYTHONPATH。输出目录以实际作业目录为准。

```bash
python examples/pvod_models_pipeline.py dataset/PVOD/station00.csv --models SeasonalNaive AutoRidge --h 96 --step 96 --season-length 96 --num-samples 3 --top-k 2 --plot --output ../../coursework/outputs/pvod
```

训练、验证、测试按时间先后约占 60%、20%、20%。上下文长度默认 672，滚动窗口和步长均为 96。AutoRidge 由 mlforecast 调用 Optuna，默认采样器种子为 0。项目自带画图函数的抽样种子为 42。报告图 1 选最接近 AutoRidge 窗口 MAE 中位数的窗口，图 2 选昨日法 MAE 最大的窗口。相似日法和对照实验都是确定性计算。

前两题脚本先从项目原始结果中按起点、时刻和步数对齐预测，再增加只用辐照度预报的回归。每个阶段只在开始时拟合一次。验证段的日照预报变化中位数决定分组，测试段固定使用这个阈值。已有 `outputs/pvod` 时可加 `--reuse` 跳过重复训练。

## 结果文件

| 文件 | 记录内容 |
|---|---|
| `results/pvod_scores.csv` | 两段总体误差和测试集分场景 MAE、RMSE |
| `results/pvod_setup.json`、`results/pvod_windows.csv` | 划分时刻、场景阈值、各窗口误差与示例选择 |
| `results/q3_cases.csv`、`results/q3_sites.csv`、`results/q3_scores.csv` | 48 个场站日、分站统计与四轮平均误差，单位为百分数 |
| `figures` | 实验报告中使用的三幅图 |
| `outputs/pvod` | 运行时生成的原始预测、调参记录和绘图数据 |

第三题的训练与评分遵循学生包中的说明。教师保管正式盲测数据。引用资料和本次实现的细节见[实验报告](实验报告.md)。
