# DeepSeek-V4.1-Flash-1214 · SGLang on 8 × NVIDIA RTX PRO 6000D

Run DeepSeek V4.1 Flash 1214 on eight RTX PRO 6000D GPUs with SGLang. Includes SM120 kernels, TP8 / EP4 inference, DSPARK speculative decoding, streaming Top-K, fused expert communication and multimodal KV cache reuse.

这套补丁用于在单机 8 张 RTX PRO 6000D 上部署 DeepSeek V4.1 Flash 1214，支持 1M 上下文、图文前缀缓存和投机解码。当前版本为 `stream-topk`，保留模型原始权重精度。可从[还原步骤](#还原当前生产版本)开始，也可以先查看[性能测试](#图文前缀复用)。

这是独立社区项目。源码补丁、脚本与测试按 [Apache-2.0](LICENSE) 开源，模型权重及外部依赖须自行取得，遵循各自许可。仓库只包含工程文件、合成测试和汇总指标。

## 流式 Top-K 和专家通信融合

在 `mm-prefix` 上保留原权重、MXFP8 激活、FP8 KV 和四草稿 DSPARK。位置筛选按原生 BF16 舍入后的分数做两遍基数选择，保留并列位置规则和最终索引顺序。块选择仍按原规则强制包含最新块。通信融合在相同 BF16 舍入点合并共享与路由专家输出，沿用当前归约顺序。分词交接要求预检与生成使用相同的账号隔离值和一致的请求体，账号标识须由可信网关设置。

- [交叉测试结果](results/stream-topk.md) 分列旧短问、持续生成和混合预填充。含思考的单请求速度和计入首字的整批吞吐分别报告。
- [Python 补丁](patches/stream-topk.patch) 和 [CUDA 源码](native/stream) 配套使用。仅在 SM120、8 卡 TP8 EP4、固定依赖和已测矩阵形状上验证。请在不同环境先核对通信布局与索引一致性。
- 更多草稿、复制提案和专家重排未纳入此配置。旧配置仍可通过 `python restore.py mm-prefix` 和原参数单独恢复。

## 图文前缀复用

追加一张图片时，保留上一轮中完全相同的前缀。第一张图片的内容、位置或长度变化时，整段重新计算。后续图片使用完整媒体摘要和相对位置核对 256-token 缓存页。账号独立隔离。仅在受支持的 Python 显存缓存树上启用，分层缓存、未支持的媒体类型和不完整的位置元数据沿用原有隔离逻辑。

| 并发 | 冷输入首字 | 追加图片首字 | 冷输入每路解码 | 追加图片每路解码 |
|---|---:|---:|---:|---:|
| 1 | 1.356 秒 | 0.173 秒 | 249.4 t/s | 306.1 t/s |
| 4 | 3.692 秒 | 0.340 秒 | 64.0 t/s | 202.6 t/s |
| 8 | 6.743 秒 | 0.528 秒 | 36.1 t/s | 133.5 t/s |

[合成图文测试汇总](results/mm-prefix.csv)取同一引擎、每路 23,393 个输入 token、最多 192 个生成 token，开启 Max 思考，温度和 top_p 均为 1。两张图预热后追加第三张，命中 23,040 个 token，新增 353 个。冷对照使用独立的空缓存。表中是各场景单批中位数，首字含思考，不含网关排队。结果不能外推为满窗口或日常流量的保证。

## 版本关系

| restore.py 版本 | 上一层 | 主要工作 |
|---|---|---|
| k | SGLang 上游 | SM120 共享专家原生算子、PCIe IPC 通信、长上下文稀疏索引、分层 Engram、前缀检查点与调度 |
| h | k | mHC 混合统计优化、单路固定验证和多人自适应预算 |
| managed | h | 上一版，统一 Python 树、按命名空间统计和定向 KV 前缀淘汰、图片前缀归属、八卡一致性检查 |
| mm-prefix | managed | 首图隔离与按页匹配，DSPARK、账号级 KV 管理、预填充和解码计时 |
| stream-topk | mm-prefix | 当前版本。稀疏索引、专家输出合并与 PCIe 归约融合、分词复用 |
| dual | h | 独立单路目标 CUDA Graph、元数据提前准备、主存分片预读、整数页索引融合和专家重排 |
| night | dual | 专家相加与 TP8 AllReduce 融合、SM120 输入打包、不同草稿长度的对照 |

补丁在 [patches](patches) 下，按上述依赖自动组合。上游为 [sgl-project/sglang 的固定提交](https://github.com/sgl-project/sglang/tree/168f85b3a1d85935da845cef2dd7fdd777329db1)。保留上游 [许可](LICENSE)。CUDA 实验运行时依赖 FlashInfer，有关生成代码遵守对应上游许可。

## 还原当前生产版本

在隔离的 Linux 工作目录中操作。准备 Python 3.12、Git、uv、可用的 NVIDIA 驱动、C++ 编译器和 Python 开发头文件。原环境使用 PyTorch 2.14.1、CUDA 13、FlashInfer 0.7.4、SGLang 1.0.0 的原生组件。具体版本见 [依赖清单](requirements.lock)。依赖清单只保存包名和版本，未归档 wheel 或软件源凭证。下列命令从本仓库根目录运行。

```bash
set -e
umask 077
sha256sum -c SHA256SUMS
git clone --no-checkout https://github.com/sgl-project/sglang.git ../sglang-source
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.lock
export TREE="$(realpath -m ../sglang-stream-topk)"
python restore.py stream-topk ../sglang-source "$TREE"
export CUDA_HOME="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export CPATH="$CUDA_HOME/include:$CUDA_HOME/cccl/include:${CPATH:-}"
python tools/compile.py "$TREE"
```

还原只读取上游 Git 对象，不会修改上游仓库。每个版本必须使用全新的目标目录。restore.py 对改动所涉及的文件校验 SHA-256。compile.py 挂接本地 wheel 提供的原生模块，编译 SM120 专用库，通过形状和已知输入的 GPU 测试后将目标目录中的运行时校验值更新为本地生成的哈希。若有可信参考库，可追加其路径作为第二个参数进行逐位对照。不要直接复制其他架构上的编译缓存。

```bash
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1214
export KV_CONTROL_FILE="$(realpath -m ../private-kv-control.key)"
# 仅首次部署到新环境时创建私钥。已有网关应使用原先约定的受保护文件。
if test ! -e "$KV_CONTROL_FILE"; then (umask 077; set -C; openssl rand -hex 32 > "$KV_CONTROL_FILE"); fi
CHECK_ONLY=1 ./serve.sh
./serve.sh
```

脚本默认只监听回环地址，端口可用 PORT 覆盖。原机器的磁盘 UUID 检查已移除，启动前需确认权重目录和缓存空间。保持模型原始精度。首次启动需进行 JIT 编译和 CUDA Graph 捕获。普通实例可选择 h 或 k，此时无需管理密钥。生产网址、账号系统、网关及机器专属服务单元不在此档案中。

## 配置、验证与边界

- [profiles](profiles) 保存模型运行参数、SPS 成本表和专家位置映射。单请求最大总长度 1,048,576，mm-prefix 和 stream-topk 输出服务上限 393,216，旧版本为 131,072，总 KV 预算 8,388,608，最多 32 路。原始 MXFP4 专家和 MXFP8 激活，第 1 层 Engram 在显存，第 14 层按八卡分片放在系统内存。HiCache 内存与 SSD 分级卸载关闭。
- managed、mm-prefix 和 stream-topk 的管理接口只供可信本地网关调用。认证文件位置已参数化。网关应按账号生成随机独立的 64 位十六进制字符串，覆盖客户端的 cache_salt。统计键为该字符串的 SHA-256 十六进制摘要。管理请求使用引擎的 set_internal_state 接口，同时校验 Bearer 与 X-KV-Control。以 portal_kv:stats 请求汇总，portal_kv:加摘要请求定向清理，操作仅在引擎空闲时执行。严禁把管理接口或管理凭证暴露给普通客户端。
- [tools/probe.py](tools/probe.py) 在空闲测试机上进行开思考的 1、4、8 路中文流式抽测。可指定 --rows 2000 和 --tokens 512。输入为临时合成，仅输出计数和速度。该抽测不复用原评测对话。tools/score.py 保留历史评分逻辑，原始输入和逐请求记录未上传，不能从汇总表反推完整评测过程。
- 历史归档校验从干净的上游对象分别还原六个版本，每版对照超过 12,000 个文件。managed 和 mm-prefix 以参数化后的管理密钥路径比较。原生共享专家库重编译后通过 4,723,904 个合成输出值的逐位对照。已进行还原版启动参数解析，未在全新机器上下载权重重跑八卡全套测试。

## 验证 stream-topk

在编译完成且 GPU 空闲时，使用与启动相同的 Python 环境运行。第一项对照当前 PyTorch 的并列与掩码行为，第二项核对块选择及页映射。应在升级 PyTorch、FlashInfer 或 CUDA 后重新验证。

```bash
export PYTHONPATH="$TREE/python"
export KM_EXACT_TRIAL="$PWD/profiles/stream"
python tools/stream/check.py
python tools/stream/check_pages.py
```

`native/stream/merged.cu` 从 FlashInfer 0.7.4 PCIe IPC 集合通信实现改编，保留 Apache-2.0 许可声明。当前运行库的 IPC 实现、块数、线程数、workspace 尺寸必须与白名单相符，其他情形退回原路径。上游布局变更须先重新核验兼容性。

## 验证 mm-prefix

在本仓库根目录和已还原的虚拟环境中运行。前两项使用真实的 Python 缓存树和合成输入，检查分支、跨页、短标识碰撞、账号隔离和定向清理。

```bash
export PYTHONPATH="$TREE/python"
export SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python
CUDA_VISIBLE_DEVICES="" python -B tools/mm_prefix/fuzz_tree.py
CUDA_VISIBLE_DEVICES="" python -B tools/mm_prefix/test_eviction.py
```

在已启动的独立测试实例上运行下面的脚本。使用与启动服务相同的 PORT，默认 30000。第一项核对追加、替换、调序和切换隔离值，第二项依次测试 1、4、8 路。

```bash
python -B tools/mm_prefix/probe_anchor.py after
python -B tools/mm_prefix/compare_batch.py
```

最终版本的 9 项色卡检查均通过。试验版本出现过调序识别错误，原版使用独立空缓存时也曾复现。保留首图变化时全量重算的保护，少数样本不能证明所有输入的数值等效。可信调用方可设置 `portal_timing=true`，在单候选的 usage 中取得预填充和解码计时。还原归档已验证 CPU 测试与启动参数，表中 GPU 成绩来自原部署。

## 实验分支

dual 的启动参数为 fixed、overlap、fused、layout 之一。night 采用 ipc4、full4、full5、full7 或 order4。实验版本仅供复测，需先还原和编译对应版本。night 还需在新检出的工作副本中编译实验模块。仓库不包含二进制或生成的第三方源码。

```bash
cd experiments
python ar_build.py
python rebuild_extensions.py lib
python packtest.py
mkdir -p shm
python -m torch.distributed.run --standalone --nproc-per-node 8 pretest.py ipc
cd ..
CHECK_ONLY=1 ./serve.sh full4
```

独立的 GEMV、FC1 代码是研究原型，未用于生产推理。FC1 回放依赖另备的 ROUTE_FIXTURES。更改 FlashInfer、编译器、通信拓扑或并行方式后，实验内核需要重新验证兼容性与数值一致性。

## 历史汇总

- [版本指数](results/rating.csv) 和 [1、4、8 路速度](results/speed.csv) 使用开思考、温度与 top_p 均为 1 的对照。H 记作 reference，指数基准 100。full4 为 100.06，K 副本为 94.84。H 的 16 题单路中位速度约 246 token/s。小幅差距未用作生产切换依据。
- [长历史回切](results/contexts.csv) 记录 H 当时的批次结果。该组使用贪心采样，勿与温度 1 的短问成绩直接对比。另附 [消融](results/ablation.csv)、[通信](results/communication.csv)、[专家内核](results/matrix.csv)、[布局回放](results/placement.csv) 和 [中断重试](results/replay-result.csv) 汇总。各表仅代表对应实验。
