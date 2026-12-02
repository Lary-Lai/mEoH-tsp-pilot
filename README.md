# MEoH TSP400 接入验证

本仓库验证 MEoH 种群管理能否接入 RoCo 的冻结版 TSP400 ACO 评估器。首次实验复用历史冻结候选，在新开发题上比较三种保留策略，再在独立新题上评估各自保留的三个候选。

| 策略 | 保留规则 |
|---|---|
| 单目标 | 按固定时间内的解质量排序 |
| Pareto | 按非支配层和目标空间距离保留 |
| MEoH 适配 | 使用上游种群更新和选父代码，按评分算子结构计算相似度 |

三个策略在 8 道开发题上从相同的 16 个候选和参照开始，冻结后使用 12 道独立题。解质量用 5.09 秒时的归一化 gap，成本用完成 12 次 ACO 迭代的实测耗时，计入初始化。另记录 2 秒和 3.5 秒时的解质量。首次实验采用零 API 的离线候选保留对照。在线搜索中的生成收益需要单独实验。

## 来源与改动

- 上游为 [LLM4AD MEoH](https://github.com/Optima-CityU/LLM4AD/blob/b099f2ca61887d0d6f87623e968d525b568a2ee7/llm4ad/method/meoh/population.py) 的 `b099f2ca61887d0d6f87623e968d525b568a2ee7`。原文件 SHA-256 为 `b33f2f904065ee2b54f64b50085e3b5916b429c41660988cd0b58a6cbbe7aaf3`。
- 本地仅替换上游种群模块的依赖导入。用本地候选对象和非支配排序接口承接上游逻辑，用评分算子集合的 Jaccard 相似度承接 CodeBLEU 语法相似度。上游以分数越高越好，两项本地目标均取负后传入。
- RoCo 求解器、候选和历史协议从本仓库的父目录读取，运行时校验其 SHA-256。数据、计时记录和运行协议保存在 Git 忽略的 `runs/pilot01/`。

## 本地运行

将本仓库放在 `D:\Roco\mEoH-tsp-pilot`。在仓库目录运行以下命令。重复运行会恢复已完成的逐题区块。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' pilot.py
```

运行入口会先检查非支配归档、父代选择和固定迭代下与原评估器的解质量一致性，再启动实验。

## 最终候选归档

首轮离线实验记录了各策略的工作种群。后续三组对照共用 `final_archive.freeze`，输入各组所有已评估候选的汇总目标。归档保留完整非支配前沿，冻结顺序优先保留质量端和速度端，有剩余名额时按归一化目标空间距离选取中间点。相同目标值的候选在完整前沿中保留，冻结时占一个名额。

运行 `check_archive.py` 可核对首轮开发集的原始评估、复现最终归档并检查端点、并列、支配和重复记录。回放写入 `runs/pilot01/archive_replay.json`。

## 等预算在线搜索

`online_search.py` 使用同一批起始候选和题目，对比单目标、Pareto 和 MEoH 适配。三组各有三批，每批 12 次生成调用，合计 108 次。通过 RoCo 本地凭据启动器运行，重复执行可复用已保存的响应和计时记录。

```powershell
& 'D:\Roco\RoCo-main-main\audit\mo_pilot\multitask_eoh\run_with_deepseek.ps1' 'D:\Roco\mEoH-tsp-pilot\online_search.py'
```

结果位于 `runs/online01/`。每批都记录含起始参照的完整非支配前沿，并从各组新候选中冻结至多三个非支配代表用于独立复验。计时期间发现 DD2 会暂停。连接失败发生在提交记录生成前时可以直接恢复。提交记录已存在而响应缺失时，先核对请求状态再恢复该调用。

## 在线搜索后的独立复验

`online_holdout.py` 核对冻结指纹后，在 16 道新 TSP400 题上比较所有入选候选及三个强参照。四种分布各 4 道。主要比较是 MEoH 与 Pareto 三批搜索结果相对强参照的超体积增量，同时记录各候选在多个预算下的 gap。统计区间反映测试实例抽样波动，三批搜索视为固定批次。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' online_holdout.py
```

实验使用零 API 调用。协议、逐题结果与汇总位于 `runs/online_holdout01/`，完成的逐题计时可在重启时复用。

## JSON 候选响应恢复

后续搜索可使用 `candidate_response.parse_candidate(content, normalize)`。解析器只去除已观测到的顶层 `"type": "json_object"`，其余字段和取值仍交给原有校验。`recover_online_candidates.py` 从历史响应重建待评估配置，在 `runs/online01_schema_recovery/` 保存候选和校验清单。原在线搜索协议、原始响应和逐批搜索记录用于审计。

运行 `recovery_evaluation.py` 可在原三批搜索题上零 API 补评配置。同场重测三个强参照和各组的冻结候选。每个时间预算比较批内最强参照，补评筛选条件为平均 gap 改善至少 0.25 个百分点且至少赢 3/4 道题。该结果用于筛选，入选候选另用新题复验。结果保存在 `runs/online01_recovery_evaluation/`，重启时读取已完成的逐题区块。

## 达标时间校准与扩量搜索

`speed_calibration.py` 在已有开发题上校准两个共同质量目标。候选的速度以达到这两个目标的平均实际用时计，未达标记为 5.09 秒，并单独记录达标率。质量仍以 5.09 秒时的 gap 为目标，同时记录 2 秒、3.5 秒的 gap。固定 12 次迭代的耗时单独记录。

`calibrated_search.py` 使用同样的三组、候选空间和起始池，在三批搜索新题上比较第 12 次和第 24 次调用后的已评估档案。每组每批 24 次，共 216 次。校验兼容已知的 JSON 模式标记。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' speed_calibration.py
& 'D:\Roco\RoCo-main-main\audit\mo_pilot\multitask_eoh\run_with_deepseek.ps1' 'D:\Roco\mEoH-tsp-pilot\calibrated_search.py'
```

输出位于 `runs/speed_calibration01/` 和 `runs/calibrated_search01/`。搜索遇到 DD2 或运行目录出现 `STOP` 文件时退出。重新执行时会恢复已保存记录。实验汇总与独立验证分开记录。

扩量搜索后的独立复验使用 `calibrated_holdout.py`。对 12 次和 24 次检查点冻结的 32 个新候选及 3 个强参照，在 16 道独立 TSP400 题上串行配对计时。正式判断以 24 次检查点的 MEoH 与 Pareto 对照，以及第二批冻结的两个端点和强参照的比较为准。数据和判定规则保存于 `runs/calibrated_holdout01/`。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' calibrated_holdout.py
```

## C3_MEOH_15 的独立确认

`confirm_c3_meoh_15.py` 用四种分布各 8 道新 TSP400 题、每题两个共同种子，比较冻结候选 `C3_MEOH_15` 和三个强参照。主要判定为 5.09 秒下的解质量与两档质量目标的达标用时。两个种子先按题合并，再进行分布分层的成对重抽样。协议、逐题数据和结果保存在 `runs/c3_meoh_15_confirm01/`。重启时会复用已经通过负载检查的计时区块。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' confirm_c3_meoh_15.py
```

## 自适应距离的结构与参数对照

`adaptive_distance_factorial.py` 在 24 道新 TSP400 题上比较原始距离和自适应距离两种结构，分别搭配旧、新两套参数。每题使用两个共同随机种子。以 2 秒内的解质量和达到两档早期质量门槛的实际用时区分短预算收益与速度收益，同时保留原两档门槛供对照。协议、配置、计时记录和汇总位于 `runs/adaptive_distance_factorial01/`。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' adaptive_distance_factorial.py
```

## 长预算质量端验证

`long_budget_quality.py` 在 16 道新 TSP400 题上比较冻结的 `C3_MEOH_15`、Pareto 候选、单目标候选和三个强参照。每题用两个共同随机种子，从同一次运行取 2、5.09、8 和 12 秒的解。以 12 秒时能否超过 `C3_MEOH_15` 为主，并验证 2 秒与 12 秒能否出现排名反转。运行日志和预设规则保存在 `runs/long_budget_quality01/`。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' long_budget_quality.py
```

## 普通调参验证

`plain_parameter_search.py` 固定自适应距离结构，用三个独立种子各抽样 12 套参数，在四种分布的四道共同开发题上筛选。每个搜索种子冻结一个短预算质量代表，以及满足开发集质量约束的早期速度代表。最终在 16 道新题、每题两个共同随机种子上，与旧参数和 `C3_MEOH_15` 一起复验。`C3_MEOH_15` 仅进入独立复验，不参与调参。全程零 API 调用，文件位于 `runs/plain_parameter_search01/`。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' plain_parameter_search.py
```

## 质量单目标与质量–速度双目标对照的准备

`prepare_objective_comparison.py` 冻结普通调参、单目标 EoH 和 Pareto EoH 的共同参数范围、开发集、独立测试集和有效评估预算。它先演练提案校验和选父，再在独立的八道校准题上选择达标时间所用的共同质量门槛。全程零 API 调用。输出位于 `runs/objective_comparison_prep01/`。

```powershell
& 'D:\Roco\.runtimes\python310\python.exe' prepare_objective_comparison.py
```

正式搜索用 `objective_comparison_search.py`，按四个配对搜索种子运行普通调参、单目标 EoH 和 Pareto EoH。每组每个种子限 24 次有效新候选评估，两个 API 组额外记录无效提案和 token。12 次和 24 次的档案都冻结。搜索完成后运行 `objective_comparison_holdout.py`，在预先留出的 24 道题上零 API 复验。运行目录分别为 `runs/objective_comparison01/` 和 `runs/objective_comparison_holdout01/`。

```powershell
& 'D:\Roco\RoCo-main-main\audit\mo_pilot\multitask_eoh\run_with_deepseek.ps1' 'D:\Roco\mEoH-tsp-pilot\objective_comparison_search.py'
& 'D:\Roco\.runtimes\python310\python.exe' objective_comparison_holdout.py
```
