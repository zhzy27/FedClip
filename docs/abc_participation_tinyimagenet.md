# CNN 部分参与与 TinyImageNet ResNet-18 验收

基线为 `target_proj` 的 `bb9c2ce`。本批只做预检与短测，正式训练需手动启动。附件目录中只有需求文本，命令由仓库已有完整 ABC 配置派生。

## 正式命令

从服务器 `system/` 使用下列两个文件。每份文件只定义一个 Bash 数组，分别加载时会替换同名的 `COMMANDS`。可将其中一份完整数组复制到调度脚本。两份均通过 Bash 语法和数组长度检查。

| 文件 | 数组顺序 | 每轮训练人数 | 全局轮次 |
| --- | --- | --- | --- |
| [CNN 六组](../system/cnn_abc_participation_commands.sh) | Cifar100、TinyImagenet 各自使用 Dir α=0.5，组内依次为 0.2、0.4、0.8 | 4、8、16 | 500 |
| [ResNet-18 三组](../system/resnet18_tinyimagenet_abc_commands.sh) | TinyImagenet 的 Dir α=0.3、0.5、1.0 | 20 | 100 |

输出根目录为 `system/abc_participation_runs/20261226_v1/<实验名>/`。每个实验有独立的 `logs`、`h5`、`checkpoints`、`final_models`。名称包含模型、数据集、α、参与率、预热、种子及总轮数。下列命令只查看其中一组配置。

```bash
source cnn_abc_participation_commands.sh
printf '%s\n' "${COMMANDS[0]}"
```

九组均从 R1 起回填并使用正确标签顺序的 CLIP 锚点。全局分组预热为 0，本地策略按全局轮号切换。R1–40 整档训练，R41 起按新增因子参数量分配步数并对所有分解层渐进冻结。每次入选训练 5 个 epoch，`legacy_global` 保留末批，步数为 `5 × ceil(本地训练样本数 / 16)`。SGD 对称学习率 0.005，F 系数 0.001，裁剪 10，锚点系数 1。关闭原型和跨轮 SVD 漂移诊断。

## CNN 的抽样与评价

- 保留注册表和按 ID 绑定的五档，按原 `select_clients` 无放回抽样，保持抽中顺序。仅入选者下载、创建优化器、训练并上传。未入选者首次用初始母模型的共享 SVD 前缀做预测，以后保留本地模型。每轮仅重测模型有变化的人，首轮覆盖所有人。
- `simple_v` 的客户端按容量构造初始模型，服务器在下一次下发前评价全体。本实现明确统一首次未入选者的来源为 S₀ 对应前缀，故不承诺重现旧版初始化轨迹。本轮本地训练结束即记录 R_t，随后的服务器聚合不修改客户端。R500 纳入评价，不需启动 R501。
- 主表 `primary_metrics` 的 `post_local_accuracy` 是全员最新模型的总正确数除以总测试样本数。读 `primary_summary.json` 的 `best` 和 `best_completed_train_count`，取包含预热的全程峰值及最早轮次。入选者另列 `selected_pre_accuracy`、`selected_post_accuracy` 和后减前的 `selected_finetune_gain`，分母均为同一批入选者的测试样本总数。`capacity_metrics` 含注册、入选、首次训练人数及全档成绩，空档的入选指标留空。
- `client_metrics` 区分下载、最新本地和初始未训练模型，标记缓存。`local_training` 仅含实际训练。`manifest.json`、主表、H5 及最终 checkpoint 保留参与记录。部分参与仅在结束时导出最新预测模型，`export_round` 为导出轮，`last_trained_round` 是本人实际最近训练轮。未入选过的人为 null，角色为 `initial_untrained_low_rank`、训练次数 0，无优化器。
- `tail_aggregation.jsonl` 记录下载和聚合、每层注册上限与入选上限、样本权重及各段贡献者和回填质量。每层以注册上限 R 为终点，按入选训练样本数归一化，加回每段缺失者对应的全局质量。无人持有的段完整回填，超过 R 的方向不补。未分解参数只对入选上传做 Avg。

## 验收结果

**真实分片预检**。九条命令在服务器隔离目录分别加 `--multi_preview`，全部通过，`training_started=false` 且实际训练次数为 0。核对了分片 α、类别、图像尺寸、锚点表及映射哈希、每轮人数、R41 切换及总轮数。CIFAR-100 使用 100×512 的 FineLabels 表，TinyImageNet 使用 200×512 的 ImageFolder 表，分片映射与缓存映射相符，无历史错序兼容。

| 数据集 | 文本缓存 SHA-256 |
| --- | --- |
| Cifar100 | `490f876c823af2bce353009d42b72c00848ae177f7a282676330f184f9ba75b3` |
| TinyImagenet | `d8d08fa55c44b92734938356fd56b1e404a852afa34982cfb0dedeb254d457ee` |

**训练短测**。均注册 20 人、五档容量，缩小每份分片，保留 5 个本地 epoch。两轮测将本地预热缩到 1 轮，四轮测缩到 2 轮。以各入选客户端显式计算的 `W_i + D_t(R) − D_t(r_i)` 做 FP64 加权复算，未分解参数独立检查普通 Avg。表中为与实际聚合的最大绝对误差，验收上限 2×10⁻⁶。步数为整个短测所有入选者之和。

| 数据与模型 | 每轮入选 | 轮数 | SGD 步数 | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| 合成 Cifar100，CNN 2000 | 4 | 4 | 80 | 1.35×10⁻⁷ |
| 合成 Cifar100，CNN 64 | 8 | 2 | 80 | 1.55×10⁻⁷ |
| 合成 Cifar100，CNN 64 | 16 | 2 | 165 | 2.21×10⁻⁷ |
| 合成 Cifar100，CNN 64 | 1 | 2 | 10 | 1.76×10⁻⁷ |
| 合成 Cifar100，CNN 64，指定边界名单 | 4 | 4 | 85 | 3.26×10⁻⁷ |
| 合成 Cifar100，CNN 64，全参与 | 20 | 2 | 210 | 1.77×10⁻⁷ |
| 真实 Cifar100 α=0.5 小样本，CNN 2000 | 4 | 2 | 40 | 3.04×10⁻⁷ |
| 真实 TinyImagenet α=0.3 小样本，CNN 2000 | 4 | 2 | 40 | 1.48×10⁻⁷ |
| 真实 TinyImagenet α=0.3 小样本，ResNet-18 | 20 | 2 | 200 | 2.81×10⁻⁷ |

- 合成数据使用非等样本量。指定名单覆盖只有最小档、无最大档、仅最大档和缺中间档，仅在测试中指定。独立矩阵测试验证零更新恢复到 D_t(R)，容差 10⁻¹⁴。重复 ID、过期下载或上传、缺失上传和样本量不符被拒绝。逐轮重算 20 人结果与缓存一致，核对未入选模型和优化器未变及所有客户端重载。C5、C15 在四轮测中首次于 R3 参加，直接执行渐进冻结。正式 R40/R41 边界另测。
- 全参与 CNN 与干净基线在相同合成数据和种子下，两轮抽样、批次、下发、上传、聚合、RNG 与主指标的轨迹一致，轨迹文件 SHA-256 为 `257bc74f5b1bf6ed8452a08adaf862d253b5c180527c44704aa2712b37e35833`。核对短测 CSV、JSON、H5 和运行清单的主指标与峰值。
- CNN 每轮 3 次下发 SVD，ResNet-18 每轮 16 次，聚合新增 0 次。TinyImageNet 的 ResNet-18 使用 RGB 64、7×7 步长 2 stem、最大池化、512 维 S4 特征和 200 类输出。核对锚点 MSE、全部 16 层冻结切片、五档客户端及服务器重载。下发缓存已释放，GPU 短测含测试探针的峰值分配约 1547 MiB，清理后约 64 MiB，进程退出后不再占用。该值不代表完整分片训练的显存需求。
- 另对比了补齐注册秩校验与导出元数据前后的两次 GPU 部分参与短测。两份真实小样本的抽样、R1 下发、批次、RNG 和逐轮主指标一致，R1 本地训练后的上传哈希已有差异。R2 服务器参数的跨运行最大绝对差在 CIFAR-100 为 1.43×10⁻⁴、TinyImageNet 为 2.58×10⁻⁴。未定位 GPU 跨进程差异原因，不能据此宣称 GPU 训练逐位可复现。表中复算误差比较的是单次运行内的聚合与独立公式。
- 本地回归套件共 127 项，CPU 执行 126 项通过，跳过的 CUDA 专项另在 GPU 通过。含旧 CIFAR-100 CNN、ResNet-8、ResNet-18。未执行完整分片的多轮训练、100/500 轮正式实验或全程性能对比。TinyImageNet α=0.5、1.0 仅用真实完整分片预检。短测不能说明正式准确率收益。

## 文件改动

- `system/utils/multi_participation.py` 新增部分参与校验、计划、评价缓存与指标。入口限制与预检位于 `system/utils/multi_group_options.py`、`multi_fc1_rank.py`、`multi_rank_partition.py`。
- `system/flcore/servers/serverMultiGroupProj.py` 和 `system/flcore/clients/clientMultiGroupSVD.py` 处理选中者生命周期与首次未入选模型。`system/utils/multi_protected_tail.py` 验证上传并按注册上限回填。
- `system/utils/multi_group_svd.py`、`multi_resnet_svd.py`、`multi_clip_alignment.py` 统一图像规格、模型与缓存校验。`multi_group_svd.py`、`single_avg_proto.py`、`multi_group_reporting.py` 处理导出、来源和评价。
- `tests/test_multi_participation.py` 新增专项回归。正式命令位于本页开头的两份脚本。
