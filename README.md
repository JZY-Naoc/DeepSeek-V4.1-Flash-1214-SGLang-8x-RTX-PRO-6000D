# SM120 八卡推理优化存档

原始 DeepSeek V4.1 Flash 1214 权重，单机八张 RTX 6000D，TP8 / EP4。生产基线是 H，当前启用账号级 KV 管理的配置为 managed。模型和运行环境需单独准备。此仓库为脱敏后的工程快照，未包含任何在线凭证、原始请求、运行日志、数据库、训练数据、设备唯一标识或机器目录。

## 版本关系

| restore.py 版本 | 上一层 | 主要工作 |
|---|---|---|
| k | SGLang 上游 | SM120 共享专家原生算子、PCIe IPC 通信、长上下文稀疏索引、分层 Engram、前缀检查点与调度 |
| h | k | mHC 混合统计优化、单路固定验证和多人自适应预算 |
| managed | h | 生产分支，统一 Python 树、按命名空间统计和定向 KV 前缀淘汰、图片前缀归属、八卡一致性检查 |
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
export TREE="$(realpath -m ../sglang-managed)"
python restore.py managed ../sglang-source "$TREE"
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

- [profiles](profiles) 保存模型运行参数、SPS 成本表和专家位置映射。单请求最大总长度 1,048,576，输出服务上限 131,072，总 KV 预算 8,388,608，最多 32 路。原始 MXFP4 专家和 MXFP8 激活，第 1 层 Engram 在显存，第 14 层按八卡分片放在系统内存。HiCache 内存与 SSD 分级卸载关闭。
- managed 的接口只供可信本地网关调用。认证文件位置已参数化。网关应按账号生成随机独立的 64 位十六进制字符串，覆盖客户端的 cache_salt。统计键为该字符串的 SHA-256 十六进制摘要。管理请求使用引擎的 set_internal_state 接口，同时校验 Bearer 与 X-KV-Control。以 portal_kv:stats 请求汇总，portal_kv:加摘要请求定向清理，操作仅在引擎空闲时执行。严禁把管理接口或管理凭证暴露给普通客户端。
- [tools/probe.py](tools/probe.py) 在空闲测试机上进行开思考的 1、4、8 路中文流式抽测。可指定 --rows 2000 和 --tokens 512。输入为临时合成，仅输出计数和速度。该抽测不复用原评测对话。tools/score.py 保留历史评分逻辑，原始输入和逐请求记录未上传，不能从汇总表反推完整评测过程。
- 归档校验从干净的上游对象分别还原五个版本，每版对照超过 12,000 个文件。managed 以参数化后的管理密钥路径比较。原生共享专家库重编译后通过 4,723,904 个合成输出值的逐位对照。已进行还原版启动参数解析，未在全新机器上下载权重重跑八卡全套测试。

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
