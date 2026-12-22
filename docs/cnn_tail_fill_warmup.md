# 尾部回填下的本地预热与渐进冻结

在服务器 `system/` 目录读取 `cnn_tail_fill_warmup_commands.sh`。数组中的两条命令从 `cnn_protected_tail_commands.sh` 第 06 组派生，各运行 100 轮，使用独立的日志、checkpoint、H5 和最终模型目录。

| 组 | GPU | 常规本地训练（完整分配秩） | 三层渐进冻结 |
| --- | --- | --- | --- |
| 01 | 0 | R1–R50 | R51–R100 |
| 02 | 1 | R1–R70 | R71–R100 |

`--multi_cnn_local_warmup_rounds` 默认 0。非零值适用于 `full_avg` 或 `previous_tail_fill` 聚合下的三层 `staged_weighted_frozen`，并须小于实际训练轮数 `-gr + 1`。客户端按零基 `download_round` 决定是否构造原有渐进调度器。预热轮执行常规本地训练，切换轮接续上一轮聚合出的服务器模型。服务器按照 `--multi_svd_aggregation` 在全部轮次使用同一种聚合。独立的服务器群组预热由 `--multi_warmup_rounds` 控制，本实验设为 0。普通 Avg 的配对命令见 `cnn_abc_ablation_commands.sh`。

## 记录与验收

- `manifest.json` 和 H5 的 `cnn_local_warmup_json` 保存预热轮数、配置和实际使用的模式、首次渐进轮次以及各阶段计划轮数。
- `local_training` 中的 `effective_local_mode`、`local_warmup_active` 和 `local_warmup_rounds` 标识当前轮。预热轮记录一个实际训练阶段，活跃秩为分配的完整秩，冻结前缀为零。切换后沿用原有渐进阶段统计。
- `primary_summary.json` 继续报告全员按测试样本量加权的微调后准确率峰值及出现轮次。数据包含 R1–R100 的预热轮和渐进冻结轮。

宽度 2000、每人 2,250 个训练样本、每轮 5 epoch 的调度检查得到以下步数。各档均为 705 步、11,250 次样本访问。

| 秩率 | 切换后的阶段步数 |
| --- | --- |
| 0.15 | 705 |
| 0.25 | 423 / 282 |
| 0.35 | 303 / 201 / 201 |
| 0.37 | 286 / 191 / 190 / 38 |
| 0.90 | 118 / 78 / 78 / 16 / 415 |

73 项专项与回归测试通过，覆盖 R50/R51、R70/R71、无效参数、三层冻结切片、主指标峰值及完整命令。

20 客户端四轮 CPU 合成验收使用宽度 64，每人每轮 15 步。省略预热参数和显式设为 0 的结果均与旧提交 `9ab9ec9` 的渐进冻结逐位一致。设置预热 2 轮后，R1/R2 的下发、批次、损失、上传、聚合和 RNG 与旧常规训练一致，R3/R4 与从同一 R2 服务器权重和 RNG 独立重放的旧渐进冻结一致。R3 的最低档与常规对照一致。

每个合成实验各测得 1,200 次训练前向、反向和 SGD 更新，以及 12 次服务器 SVD。混合阶段 CSV、JSON、H5 和两类模型重载通过检查。四轮合成实验的主指标峰值出现在预热 R2。正式 `pat_20` 百轮准确率留待实验测量。

## 论文 A/B/C 消融

模块 A 为 `previous_tail_fill`，模块 B 为前 50 轮常规训练、后 50 轮三层按新增参数量渐进冻结，模块 C 为 CLIP 文本锚点 MSE。基准及 04、06、08 组沿用历史结果。

在服务器 `system/` 目录读取 [cnn_abc_ablation_commands.sh](../system/cnn_abc_ablation_commands.sh) 的 `COMMANDS` 数组。文件包含待补的四组完整命令，各自使用 `cnn_abc_ablation_runs/pat20_w2000_seed0_R100_v1/` 下的独立子目录。

| 组 | GPU | 聚合 | R1–R50 本地训练 | R51–R100 本地训练 | CLIP 系数 |
| --- | --- | --- | --- | --- | --- |
| 02 Base+A | 0 | `previous_tail_fill` | 常规 | 常规 | 0 |
| 03 Base+B | 1 | `full_avg` | 常规 | 三层渐进冻结 | 0 |
| 05 Base+AB | 2 | `previous_tail_fill` | 常规 | 三层渐进冻结 | 0 |
| 07 Base+BC | 3 | `full_avg` | 常规 | 三层渐进冻结 | 1 |

第 07 组使用按 CIFAR-100 `fine_label_names` 修正顺序的 CLIP 缓存。四组关闭 Actual 与 FP64 Reference SVD 漂移诊断。服务器全程按 `primary_metrics.server_aggregation` 所示方式聚合，本地切换发生于零基 `download_round=50`。

主结果读取 `primary_summary.json` 的 `best` 和 `best_completed_train_count`。它们对应 R1–R100 的全员按测试样本数加权的微调后准确率峰值及首个达到峰值的轮次。样本访问量、SGD 步数和 CE/F/CLIP 损失读取 `local_training`。第 03、05、07 组的 `cnn_rank_stages` 保存阶段实跑步数和三层活跃秩、冻结秩。第 02 组的三层全程使用 `capacity_manifest.json` 的完整分配秩，冻结秩为零。逐客户端和五档微调前后准确率分别见 `client_metrics` 与 `capacity_metrics`。

八组均通过正式参数入口的 `--multi_preview`，并完成 91 项单元与回归测试。四组使用 20 客户端、完整五档、宽度 64 的 CPU 合成分片训练四轮。每人每轮执行 15 步。合成客户端有 33、34 或 35 个训练样本，以检查不同训练样本数下的聚合。普通 Avg 与按实际下发分量回填均用 FP64 独立复算，逐参数最大绝对误差小于 `2e-7`。宽度 2000 的正式预算另用调度器核验，各档与上表一致。

02 与 05 的 R1–R2 训练轨迹一致。03 与 05 的首轮在聚合前一致。03 与 07 的初始母模型、首轮下发和全部训练批次一致，07 记录了 CLIP 损失。03 在 R1–R2 与改动前的普通 Avg 常规训练一致，从同一 R2 母模型和 RNG 独立重放的旧渐进冻结在 R3–R4 也一致。合成短测用于检查实现与训练口径。
