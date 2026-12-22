# ResNet 尾部回填与预热渐进冻结

从服务器 `system/` 读取 [resnet_abc_ablation_commands.sh](../system/resnet_abc_ablation_commands.sh) 的 `COMMANDS` 数组。五个实验使用独立的输出目录，可以并行启动。

| 组 | GPU | 网络 | 聚合 | 本地训练 | CLIP 系数 |
| --- | ---: | --- | --- | --- | ---: |
| 01 | 0 | ResNet-18 | `previous_tail_fill` | R1–40 常规，R41–100 全 16 层渐进冻结 | 1 |
| 02 | 1 | ResNet-8 | `full_avg` | 全程常规 | 1 |
| 03 | 2 | ResNet-8 | `previous_tail_fill` | 全程常规 | 1 |
| 04 | 3 | ResNet-8 | `full_avg` | R1–40 常规，R41–100 全 6 层渐进冻结 | 1 |
| 05 | 4 | ResNet-8 | `previous_tail_fill` | R1–40 常规，R41–100 全 6 层渐进冻结 | 1 |

五组均使用 CIFAR-100 `dir_0.3`、20 个客户端全参与、dense 母模型和五档秩率 `.50/.40/.29/.20/.12`。CLIP 使用 `Cifar100_FineLabels_ViT-B-32_a_photo_of_OBJ.pt`，标签映射与真实分片核对。ResNet-8 取 S3 池化后投影到 512 维的特征，ResNet-18 取 S4 池化后的 512 维特征。

## 两条独立的执行路径

`--multi_resnet_local_warmup_rounds` 默认 0。正数适用于 `full_avg` 或 `previous_tail_fill` 搭配 `staged_weighted_frozen`，须小于实际总轮数 `-gr + 1`。预热期间直接按完整分配秩训练。切换轮从上一轮聚合所得的母模型继续训练。`--multi_resnet_schedule_layers all_factorized` 选择全部低秩残差卷积，省略该参数的渐进实验仍只调度最后一个残差阶段。阶段步数按该阶段各调度层新增的 U/V 参数量之和分配。总 SGD 步数取 `local_epochs × len(train_loader)`。

`previous_tail_fill` 从首次聚合起使用当轮下发的 SVD 缓存，按训练样本量加权恢复各客户端缺失的秩段。它只补到实际最大客户端秩；公共段系数为零。所有实际秩一致时直接保留普通 Avg 结果。卷积矩阵展开沿用 ResNet 的空间拆分。回填与 ResNet 下发共用一个缓存，聚合后释放。ResNet-8 每轮下发 6 次 SVD，ResNet-18 每轮 16 次。回填阶段复用原分量，额外 SVD 数为 0。

## 日志和主结果

- `resnet_downloads` 记录实际调用次数、矩阵形状、各容量整数秩和耗时。`tail_downloads` 与 `tail_segments` 记录实际下发分量所对应的客户端秩、秩段拥有者、样本质量和回填系数。两份下载记录描述同一批 SVD 调用。
- `local_training` 记录配置模式、实际模式、预热状态及实际调度层。`resnet_rank_stages` 记录新增 U/V 参数量、计划与实际 SGD 步数、样本访问、活跃秩和冻结秩。常规训练记录为一个完整秩阶段。任务预算由各客户端实际分片决定。
- `primary_summary.json` 的 `best` 和 `best_completed_train_count` 仍是全 100 轮测试样本量加权微调后准确率峰值及首次出现轮次。新增的 `resnet_accuracy_windows` 从同一批逐轮记录计算 R1–40 与 R41–100 峰值、R40／R41／R100 准确率和 R81–100 平均准确率。四种 ResNet-8 方法使用相同时间窗口。缺失的评估点留空，并记录各窗口的观测数。

## 验收

五条命令均用服务器实际 `dir_0.3` 分片通过 `--multi_preview`。修正后的 CLIP 缓存通过完整 100 类映射核验。96 项本地单元及回归测试通过，覆盖同秩精确回退、旧聚合、预热边界和准确率窗口。

旧 CNN 的八组 A/B/C 消融命令均通过合成分片入口预检。ResNet-8 四组完成 20 客户端、五档容量、四轮 CPU 合成训练。合成训练样本量每客户端为 2–4，均保留 5 个本地 epoch。02/04 与 03/05 各自前两轮的下发、批次、损失、上传、聚合和评价一致。02/03 与 04/05 各自在首轮聚合时开始产生差异。两组预热实验在 R3 切换、最低档与同起点的常规训练一致。普通 Avg 和六层回填逐层独立复算的最大绝对偏差为 `2.55e-7`。

ResNet-18 完成相同客户端和容量设置下的三轮 CPU 合成训练，R1 常规训练，R2–R3 全 16 层渐进冻结，三轮都执行回填。逐层复算的最大绝对偏差为 `2.62e-7`。两种网络在渐进阶段的冻结和未开放切片逐元素保持，已开放新增切片和分类头正常更新。五组的服务器权重和五档客户端权重均通过严格重载，H5 与 JSON 的训练记录和主指标对齐。合成短测用于验收流程和计算口径。

使用两种真实网络结构分别在本地 CUDA 上连续执行三轮共享 SVD 缓存探针，每轮实际调用次数分别为 6 和 16。ResNet-8 和 ResNet-18 的分解缓存分别占约 8.3 MiB 和 80.9 MiB 的已分配显存。每轮释放后，已分配显存均回到该探针的基线。这些测量只覆盖下发缓存与释放。
