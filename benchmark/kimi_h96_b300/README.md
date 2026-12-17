# Kimi K3.1 DSA 在 B300 上的单层 Decode 基准

在实际 B300 上对比同一份 FP8 分页输入的两级和三级 K 流水线。每个计时单元包括
2-CTA 稀疏 MLA 和必要的卡内 Split-KV merge。八卡模式另测跨卡输出归约。
计时从已生成的本地索引开始，排除 Indexer、TopK 选择、DCP 索引压紧、KV 写入和模型其他层。

## 运行

在 FlashMLA 仓库根目录运行。需要 Linux、可用的 B300、支持 SM100f 的 CUDA Toolkit
（12.9 及以上）、与工具链匹配的 CUDA 版 PyTorch，以及 C++20 编译器。
八卡模式需要一台机器上的八张 B300 和支持 CUDA Graph 的 NCCL。
脚本直接用 NVCC 编译仓库中的 D576 CUDA 源码，不需要安装 FlashMLA 的 Python 扩展。

```bash
git submodule update --init csrc/cutlass

# 只有 CPU 时可先核对形状和每卡 FLOPs。此命令不生成耗时。
bash benchmark/kimi_h96_b300/run.sh --dry-run --rows 16 512

# 单卡先核对小并发和 512 行，再跑完整矩阵。
CUDA_VISIBLE_DEVICES=0 bash benchmark/kimi_h96_b300/run.sh --rows 16 512 --output check.csv
CUDA_VISIBLE_DEVICES=0 bash benchmark/kimi_h96_b300/run.sh --output local.csv

# 单机八卡。每卡一个进程，使用 torch.distributed.run 启动。
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 GPUS=8 bash benchmark/kimi_h96_b300/run.sh --output eight.csv
```

默认在当前目录生成 `kimi_h96_b300.csv` 和同名 JSON。指定 `--output` 可换名，
重复使用同一文件名会覆盖旧结果。建议保留构建日志和运行时的 `nvidia-smi` 输出，
在独占、稳定频率的设备上复测。用 `PYTHON=/path/to/python` 选择解释器。

## 对照设计

《乱谈 Kernel 之优化 KimiK31 DSA》讨论的主要形状为 H96、QK 576、V 512、
TopK 2048，重点检查无分片的 512 行和 DCP8 平均每卡 256 个 KV。
没有取得作者的完整 benchmark 脚本。以下是本仓库的可复现设置，索引分布、缓存池大小、
采样次数和归约实现均为本基准的选择。

| 参数 | 默认值 |
| --- | --- |
| 查询行数 `--rows` | 1、2、4、8、16、32、64、128、256、512，可传多个整数 |
| 单行输入 | BF16 Q [96,576]，一个共享 KV head，BF16 O [96,512]，FP32 LSE |
| KV 格式 | 每页 64 个 token。每条 656 B，含 512 个 E4M3、4 个 FP32 缩放因子和 64 个 BF16 RoPE 分量 |
| 全局池 `--kv-slots` | 1,048,576 个 token，须是 2048 的正整数倍 |
| `--scale`、`--seed` | 1/√192、31。可指定模型的实际缩放因子 |
| 卡内 Split | 行数 ≤8、≤16、≤32、>32 时为 8、4、2、1，直接调用生产调度函数 |
| 每次查询 | DCP1 用 2048 个唯一索引。DCP8 每卡用 256 个唯一索引，保留 2048 容量和设备端长度，尾部为 -1 |

两版均使用两级 FP8 原始数据缓冲、四级索引缓冲和两块独立的 BF16 K 缓冲。
对照版每两块 K 循环一次。生产版在 Q 的 UTCCP 完成后，复用 Q 的共享内存作为第三块 K。
生产入口默认三级。两版用相同的编译参数、输入、Split 策略和合并逻辑，各自持有输出与临时缓冲。
小并发 DCP8 的每个非空 Split 可能只做一两个 Tile，此时第三块 K 没有被用到。

每行对八个 owner 分层随机采样，打乱 2048 个全局索引的顺序。
全局 slot = 本地 slot × 8 + owner。每个 rank 压紧属于自己的 256 项，保持其相对顺序。
全局和本地缓存均在计时前建立。同一形状重复访问固定输入，可能命中 L2。
索引均衡是实验设定，未模拟实际请求间负载倾斜。

| 运行方式 | dcp | scope | 每次计时覆盖的工作 |
| --- | ---: | --- | --- |
| 单卡或八卡 | 1 | local | 每张卡独立访问完整 2048 项，作为无分片对照 |
| 单卡 | 8 | local | 只执行 rank 0 的 256 项，估计均衡分片的本地开销 |
| 八卡 | 8 | local | 八个 rank 并发执行各自的分片，不含跨卡通信 |
| 八卡 | 8 | with_nccl | 本地计算，FP32 LSE 全局 MAX，加权 O 和分母的打包 SUM，以及归一化 |

八卡各进程用同一随机种子重建 Q 和全局 KV，按 rank 选取不同的分片。
所有 GPU 的测量顺序相同。每轮取八个 rank 的最慢值，再计算分位数。
计时前的 barrier 和汇总测量值的通信均在事件范围之外。
`with_nccl` 覆盖本基准的两次 AllReduce 和逐元素运算，不能当作整个模型的 TPOT。

## 计时和校验

- 两版先分别预分配缓冲，在非默认 stream 上做 3 次初始化，再捕获 CUDA Graph。
  默认 `--graph-batch 4` 次 decode 组成一个图，`--warmup 10` 次未计时回放。
- CUDA Events 记录 `--samples 21` 轮，每轮 `--iters 20` 次回放，按实际调用次数归一为 µs。
  交替采用两级先跑和三级先跑。分位数针对每轮的平均单次耗时。
  `--eager` 关闭图捕获，每轮直接调用 20 次，可能包含主机提交空隙。
- 计时前后检查所有输出有限、两版全部行对齐，并对首尾行做独立 FP64 Attention 校验。
  含 NCCL 的结果对齐完整 DCP1 参考。O 的绝对和相对容差为 0.015 和 0.02，LSE 均为 0.002。
  校验、数据生成、编译、分配和捕获都不计入延迟。

## 读结果

终端打印每个形状的 P50 延迟、每卡有效 TFLOPS 和三级加速比。CSV 的 `s2_` 和 `s3_`
分别表示两级和三级。JSON 另含每轮原始计时、运行参数、GPU、编译器和提交信息。

| 字段 | 定义 |
| --- | --- |
| `p50_us`、`p95_us`、`min_us` | 单次 Decode 的轮均延迟中位数、P95 和最小值 |
| `useful_tflops` | 2 × rows × local_k × 96 × (576 + 512) / (P50_µs × 10⁶) |
| `mma_tflops` | 2 × rows × local_k × 128 × (640 + 512) / (P50_µs × 10⁶)，含物理 head 和 QK 补齐 |
| `best_useful_tflops` | 用最小轮均耗时计算的每卡有效吞吐 |
| `s3_speedup` | 同一场景下两级 P50 / 三级 P50，超过 1 表示三级更快 |
| `s2_dcp1_over_current`、`s3_dcp1_over_current` | 同一行数和级数下 DCP1 的 P50 / 当前场景的 P50 |

两种 FLOPs 都只统计 QK 和 PV。物理量按本实现 128 个物理 head 和两个 320 宽 QK 分片推导，
未读取硬件性能计数器。DCP8 按本卡 256 项计算，通信只增加耗时。512 行时 DCP1 的有效量为
219,043,332,096 FLOPs，DCP8 每卡为 27,380,416,512 FLOPs。
只有在分子、计时范围和输入条件一致时才适合与外部数据比较。

## 回归

GitHub Actions 在 CPU 上使用 PantheonSim 对照两版 Kernel 的 SASS 数值结果，
另用八个 Gloo 进程检查分片和 LSE 归约公式。这些任务不产生 B300 性能数字。
