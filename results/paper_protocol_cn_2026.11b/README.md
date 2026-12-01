# AlphaForge 论文设定复现（cn_2026.11b）

按论文的实验设定跑的复现：逐年重训，训练期从 2010-01-01 开始逐年延长，验证期是测试年的前一年，测试年 2018–2022（AlphaData 划分 `AF2018`–`AF2022`）。股票池 CSI300、CSI500，种子 0–4，共 50 次运行。

- 数据：AlphaData 快照 `cn_2026.11b`（2009-01-05 至 2026-10-23），前复权导出 `qlib-last`，快照哈希 `51b0cce2c36bb28026327445a535fa945278f4603fbfc3cdb61a588a35d59fba`
- 代码：`paper-reproduction` 分支，提交 `71e706b`（每次运行的 `meta.json` 里有记录）
- 挖掘：`train_AFF.py --zoo_size=100`；组合：`combine_AFF.py --n_factors=10 --window=inf`
- 预测标签：`Ref(vwap,-21)/Ref(vwap,-1)-1`
- 运行：`python run_paper_protocol.py --snapshot=cn_2026.11b --workers=1`；汇总：`python eval_paper_protocol.py --snapshot=cn_2026.11b`

## 结果与论文表 1 对比

汇总方法与作者的 `exp_AFF_calc_result.ipynb` 相同：每个种子把五个测试年的每日 IC 拼在一起取平均，再对种子取均值和标准差。

| 股票池 | IC (%) | 论文 IC | RankIC (%) | 论文 RankIC |
|---|---|---|---|---|
| CSI300 | 1.77 (1.28) | 4.40 (0.56) | 2.17 (1.51) | 5.89 (0.69) |
| CSI500 | 1.27 (1.02) | 2.84 (0.58) | 2.74 (1.31) | 5.57 (0.58) |

按测试年（5 个种子平均，%）：

| 测试年 | CSI300 IC | CSI300 RankIC | CSI500 IC | CSI500 RankIC |
|---|---|---|---|---|
| 2018 | 5.23 | 5.95 | 5.21 | 5.36 |
| 2019 | −2.79 | −3.41 | −2.91 | −2.82 |
| 2020 | −0.64 | −1.26 | −2.07 | 0.37 |
| 2021 | 1.21 | 1.78 | 3.61 | 6.34 |
| 2022 | 5.88 | 7.84 | 2.52 | 4.50 |

2018 和 2022 年接近或高于论文平均，2019、2020 年为负，整体未达到论文数字，原因尚未排查。

## 文件

| 文件 | 内容 |
|---|---|
| `summary.csv` | 上面的总表（含 ICIR、RankICIR） |
| `by_year.csv` | 按测试年的表 |
| `daily_ic.csv` | 每个运行在测试期每天的 IC、RankIC |
| `registry.csv` | 每次运行一行：代码 commit、快照哈希、评估次数、因子数、耗时 |
| `runs/<运行名>/config.json`、`meta.json` | 运行配置；代码版本、数据来源、评估次数、时间 |
| `runs/<运行名>/csv_zoo_final.csv` | 最终因子池的表达式和训练期指标 |
| `runs/<运行名>/candidates.csv.gz` | 全部候选公式、训练期指标、是否入库及原因 |
| `runs/<运行名>/z_bld_zoo_final.pkl.gz` | 最终因子池（解压后可直接给 `combine_AFF.py` 用） |
| `runs/<运行名>/pred_*.pt.gz` | 动态组合在验证期和测试期的每日预测（天 × 股票） |
| `logs/runner.log` | 批量运行进度 |
| `logs/runner_failed_1646_gpu_driver_crash.log` | 第一次批量运行的失败记录：3 个进程同时首次读数据，qlib 子进程耗尽虚拟内存，显卡驱动掉线 |
| `logs/*.log.gz` | 每次运行的挖掘、组合日志 |
