# CNN 分区与历史尾部回填的配对诊断

以 `target_proj` 的 `738fa51` 为基线。六条命令使用 Cifar100 `pat_20`、20 人全参与、K1、宽度 2000 和五档固定容量。正式预算为 R1–R100，每人每轮 5 个 epoch。服务器真实分片预检确认每人有 2,250 个训练样本，对应每轮 705 步和 11,250 次样本访问。

## 启动配置

从服务器的 `system/` 加载 [cnn_aggregation_direction_commands.sh](../system/cnn_aggregation_direction_commands.sh)。该文件只定义 `COMMANDS`。各实验的检查点、日志、H5 和最终模型位于 `system/cnn_aggregation_direction_runs/pat20_w2000_seed0_R100_20261227_v1/` 下的独立目录。

| 编号 | CLIP 系数 | 实际训练使用的聚合 |
| --- | ---: | --- |
| 01 | 0 | P，`rank_partition` |
| 02 | 0 | F，`previous_tail_fill` |
| 03 | 0 | M，`rank_partition_match_fill_norm` |
| 04 | 1 | P，`rank_partition` |
| 05 | 1 | F，`previous_tail_fill` |
| 06 | 1 | M，`rank_partition_match_fill_norm` |

```bash
source ./cnn_aggregation_direction_commands.sh
bash -c "${COMMANDS[0]} --multi_preview"
```

`--multi_agg_pair_diagnostics 1` 每轮保存方向诊断。`--multi_agg_pair_eval_rounds` 指定需要虚拟下发和逐客户端贡献复算的轮次。两者省略时沿用旧 P/F 的训练路径。M 在关闭诊断后仍计算当轮匹配系数，保存在聚合日志。正式六条全部打开配对诊断，虚拟下发轮次为 R1、5、10、20、30、40、50、60、70、80、90、100。

## 计算与日志

各层保存实际下发的低秩前缀和最大档真实 SVD。P 路径通过原 SVD 观察器读取三元组，F 路径复用共享下发缓存。用实际平衡因子恢复基准 B，避免把未下发的 W−B 当作学习量。每层分别按实际整数秩划段。

- P 对每个秩段中已有的 U 列、V 行先相乘，再按该段拥有者的训练样本量加权。
- F 在普通全员 Avg 上按未拥有该段的样本质量加回实际下发尾部。
- M 使用 `B + alpha * (P-B)`。三个分解矩阵的增量平方和用 FP64 累加，`alpha = norm(F-B) / norm(P-B)` 是统一标量，共同作用于三层所有位置。未分解参数、偏置及分类头复用相同的一次普通 Avg。M 的实际下载沿用 P 的逐客户端 SVD 调用方式。

若前缀重构的相对误差超过 `1e-4`，或分区范数过小而回填范数仍非零，日志会标记 M 无法匹配。P/F 可继续走各自的正式分支，M 正式训练会记录原因并报错。全层同秩时三个候选均采用原 Avg。

`aggregation_pair.jsonl` 每轮追加，最终汇入 CSV、JSON、H5 及 manifest。

| 表名 | 内容 |
| --- | --- |
| `agg_direction` | 三层分别及全局的范数、点积、余弦、全局 alpha、方向差、写回范数误差和复算误差 |
| `agg_segment_updates` | 实际边界、贡献者、样本质量、旧段范数和 P/F 段增量 |
| `agg_client_updates` | 抽样轮逐客户端、分解层与容量档的 P/F 加权贡献 |
| `agg_candidate_metrics` | 按客户端、五档、最小档、最大档及全员汇总的正确数、准确率、CE、CLIP MSE |
| `agg_candidate_comparisons` | 同一批上传的 P/F、P/M、M/F 准确率百分点差、CE 与 MSE 差和正误翻转 |
| `agg_candidate_real_pre` | 下一次真实 PRE 对应上轮正式候选的正确数、预测变化和最大 logits 差 |
| `agg_candidate_cost` | 虚拟下发额外 SVD、时间和 CUDA 内存采样 |

虚拟候选逐个推理并释放，使用下一轮普通 SVD，对同一客户端的测试样本顺序配对。每个候选的三次 SVD 与训练下发分开计数。候选 MSE 采用核验过的 fine-label 缓存和原始 `base_output`。训练 CLIP 关闭时，锚点仅供候选评价使用。评价缓存缺失时该列为 null，表中记录原因。最后一次虚拟下发标为 R101，正式指标来自各轨迹 R1–R100 实际训练后的 POST。

## 对照汇总

传入各次运行中直接包含 `primary_metrics.json` 的日志目录，可传六份，也可只传两份 M 轨迹。

```bash
python compare_aggregation_direction.py /path/to/run_clip0 /path/to/run_clip1 > aggregation_direction_summary.json
```

汇总分别显示 CLIP 关和开的单次运行峰值、峰值轮次、逐档 PRE/POST、同轮胜负，以及 R1–40、41–70、71–100、51–100 的统计。轨迹内配对结果单独列出。P/M 主要检验全局幅度，M/F 比较全局等范数下的方向。三个分解层整体的等范数不保证单层或各容量前缀等范数。

## 验收

- 六组服务器真实分片预检通过。对照四份历史配置，共同训练参数一致。六条 effective 配置只在聚合、CLIP 系数、GPU、实验名及输出目录相关字段变化。六条评价缓存均通过类别映射校验，SHA-256 为 `490f876c823af2bce353009d42b72c00848ae177f7a282676330f184f9ba75b3`。
- 宽度 64 CPU 和宽度 2000 CUDA 各完成六组两轮短测。每组注册 20 人，五档，不等量合成样本。每组实际 210 次更新，末轮只生成下一轮候选预测。各组通过模型重载及 H5 与 JSON 一致性检查。
- CPU 同一轨迹开关诊断的下发、批次、上传、聚合、RNG 和主指标逐项一致。P/F 两种 CLIP 条件与 `738fa51` 的对应轨迹也一致。同一 CLIP 条件的 P/F/M 首轮母模型、下发与批次一致。
- 正式宽度 CUDA 短测中，六组的 R1 虚拟下发与真实 R2 PRE 的最大 logits 差为 0，预测变化为 0。三层整体最大写回范数误差为 `3.18e-9`，独立回填复算最大 Frobenius 误差为 `1.27e-5`，分段关系最大误差为 `3.08e-6`。FP64 小矩阵逐槽复算覆盖非等样本量、重复秩、卷积排列、零更新、局部相消、放大系数超过 1、同秩回退与最大档外残差。
- 原 CUDA 设置下，六条轨迹的开关诊断对照具有一致的 R1 下发、批次和 RNG，差异已在 R1 本地上传出现。R2 客户端恢复权重最大绝对差为 `1.11e-3`，logits 最大绝对差为 `0.243`，每个配对的 59 个测试样本中最多改变 1 个预测。诊断内同起点候选比较与这种跨进程比较使用不同的参照。测试中对无 CLIP 的 P 轨迹开启 PyTorch 和 cuDNN 确定性后，下发、批次、上传、聚合、主指标和 RNG 均逐位一致。正式数组继续使用历史 CUDA 算子设置。
- 正式宽度短测中原 P/M 下载仍为每轮 60 次分解，F 仍为每轮 3 次。每次候选评价增加 9 次 SVD。两轮累计候选下发、推理与真实 PRE 复核耗时约 4.25–4.94 秒。配对计算和快照约 14.90–19.48 秒/轮，其中抽样轮包含逐客户端贡献复算。虚拟候选阶段抽样 CUDA 分配量最大增量约 36.86 MiB。抽样值不包含可能瞬时释放的算子工作区。上述耗时来自合成小分片和本机 RTX 3070 Ti，真实全量测试集的推理成本另计。
- 回归套件 56 项中 55 项通过，1 项 CUDA 专项在 CPU 回归中跳过。两轮合成短测用于验证流程和算术，正式百轮结果尚待运行。

短测产物在本机 `D:/CodexTemp/aggregation_direction_20261227/`。服务器预检使用隔离临时目录 `/tmp/fedclip_agg_direction_uxBmhQgC/`。

## 修改位置

- `system/utils/multi_aggregation_direction.py` 实现最大下发档基准、全局范数匹配、独立复算、候选推理及日志。
- `system/flcore/servers/serverMultiGroupProj.py` 接入当轮下载、写回调度和真实 PRE 复核。`clientMultiGroupSVD.py` 复用 SVD 观察器和本地缓冲区恢复逻辑。
- `system/utils/multi_rank_partition.py` 与 `multi_protected_tail.py` 接受已计算的平均和候选，在原入口写回。`multi_group_options.py`、`multi_group_reporting.py` 接入预检和结果导出。
- `system/cnn_aggregation_direction_commands.sh` 提供六组启动项。`system/compare_aggregation_direction.py` 提供只读汇总。`tests/test_multi_aggregation_direction.py` 覆盖公式与配置边界。
