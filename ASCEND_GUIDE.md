# MiniVLLM 在 Ascend A2 环境的工作指南

> **每次开工前先读本文件。** 本项目原是 CUDA 环境编写，README/HowToApproachvLLM 里的步骤不能直接照抄。

---

## 0. 核心规则（最重要）

1. **所有操作都在容器内进行**，宿主机只用来启动/管理容器，不在宿主机装任何东西。
2. **不用 nv / nvidia 相关命令**（nvcc、nvidia-smi 等）；NPU 状态一律用 `npu-smi info`。
3. **不要直接照 README 跑**：`uv sync` 会装上 CUDA 版 torch 和 vllm，会破坏容器内已配好的 Ascend 环境。容器里 torch/torch_npu/vllm/vllm_ascend 都已就绪，缺什么单独 pip 装。
4. pip 用清华源：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple <包名>`；需要外网时走宿主机代理（见 §3）。
5. 工作目录在容器内是 `/home/qyh/MinivLLM`（宿主机 `/home` 挂载进容器）。
6. **代码必须同时支持 CUDA 和 NPU**（用户要求）。改代码要走设备抽象层（`src/myvllm/utils/device.py`），不要写死 `torch.cuda` 或 `torch.npu`；CUDA 无法在本机验证，但代码路径必须保留。

---

## 1. 硬件 / 宿主机环境

| 项目 | 值 |
|---|---|
| 服务器 | openEuler 2203 SP4，**aarch64 (arm64)**，机器名 ucm-e2etest-pc-a2 |
| 加速卡 | 8 × Ascend 910B3（A2 环境），npu-smi 25.5.2 |
| 当前占用 | NPU 0/1 常被他人 `VLLMWorker_TP` 占用（约 56GB/64GB）；NPU 2–7 空闲。**开工前用 `npu-smi info` 确认** |
| 代理 | 宿主机 `127.0.0.1:7898`（ssh -L 隧道到 47.102.158.188:7890 的 **HTTP 代理**，不是 socks） |

注意：宿主机 shell 的 `http_proxy`/`https_proxy` 环境变量是**空的**（配置都被注释掉了），`start_container.sh` 里 `-e http_proxy=$http_proxy` 因此传不进去，进容器后要手动 export（见 §3）。

---

## 2. 镜像与容器

- **镜像**：`quay.io/ascend/vllm-ascend:nightly-releases-v0.26.0rc`，**IMAGE ID `52286fe1c75c`**（约 18GB）
- **容器内已预装**（不要再装）：
  - Python 3.12.13
  - torch `2.10.0+cpu` + torch_npu `2.10.0.post4`
  - vllm `0.26.0+empty`（源码在 /vllm-workspace/vllm）+ vllm_ascend `0.19.1rc2.dev1373`（/vllm-workspace/vllm-ascend）
  - triton `3.5.0` + triton_ascend `3.2.2`
  - transformers `5.14.1`、numpy `1.26.4`
  - **没装 uv**（项目 README 用 uv，但这里不需要）
  - 我们已补装：`xxhash`、`pytest`
- **已建容器 `minivllm-a2`**（2026-08-28 创建，`--net=host --privileged --shm-size=256g`，挂载 /home /data /tmp）
- **新建容器**（宿主机上执行）：
  ```bash
  cd /home/qyh/MinivLLM
  bash script/start_container.sh 52286fe1c75c <容器名>
  ```
  参数顺序：镜像 ID 在前，容器名在后。
- **进容器**：`docker exec -it minivllm-a2 bash`；命名别和已有容器撞：现有 `codex-a2-ucm-*`、`ucm-0230-yhq`、`lzx-0230` 等。

---

## 3. 网络：代理、pip 源与模型

进容器后**每次都要**先设置：

```bash
export HOME=/home/qyh            # 容器内是 root，不加则 ~/huggingface 会解析到 /root
export http_proxy=http://127.0.0.1:7898
export https_proxy=http://127.0.0.1:7898
export no_proxy=localhost,127.0.0.1
export HF_HUB_OFFLINE=1          # 模型已缓存，离线模式避免走 flaky 代理
export HF_HUB_CACHE=/home/qyh/huggingface/Qwen3-0.6B
```

- pip 装包优先清华源：`pip install -i https://pypi.tuna.tsinghua.edu.cn/simple <包名>`
- 下新模型：`export HF_ENDPOINT=https://hf-mirror.com` 走镜像（直连 HF 的代理会 SSL 中断）；`snapshot_download("org/model", cache_dir=...)` 放本地。
- **Qwen3-0.6B 已下载**：`/home/qyh/huggingface/Qwen3-0.6B/`（hub 缓存布局，1.5GB）。`/home/huangmy/.cache/huggingface/hub` 里的 Qwen3-32B 是别人的，勿用。
- **transformers 5.x 坑**：`AutoTokenizer.from_pretrained(model, cache_dir=...)` 不再把 `cache_dir` 当 hub 缓存根解析（会直接联网失败）。`main.py` 已加 `resolve_model_dir()`：本地命中 snapshot 目录，否则回退原逻辑。

---

## 4. 双后端架构（CUDA + NPU，本次改造核心）

### 设备抽象 `src/myvllm/utils/device.py`

导入时自动探测：`torch.cuda.is_available()` 优先，否则 `torch.npu.is_available()`（需 torch_npu），都没有则 cpu。对外提供：

- `device_str(rank)` → `"cuda:0"` 或 `"npu:0"`
- `synchronize / set_device / empty_cache / reset_peak_memory_stats / memory_stats / mem_get_info / current_device`
- `to_device(tensor, rank, non_blocking)`、`make_graph()`（CUDAGraph / NPUGraph）、`get_device_module()`
- `is_npu() / is_cuda() / is_available()`、常量 `DEVICE_TYPE`

已接入：`model_runner.py`、三个 benchmark、`utils/__init__.py` 导出。**新代码一律走这些函数，不要直接摸 torch.cuda/torch.npu。**

### 条件编译 `src/myvllm/utils/compile.py`

`@torch.compile` 在 NPU 上不可靠（Inductor 对部分形状 `NoTritonConfigsError`，某些编译产物会设备端出错）。`maybe_compile` 装饰器：**CUDA 上等价于 torch.compile，NPU 上直接 eager**。已应用到 `sampler.py / layernorm.py / activation.py / rotary_embedding.py`。

### 与 CUDA 原版行为的差异（均为 NPU 专用分支，CUDA 路径未动）

| 文件 | 改动 |
|---|---|
| `engine/model_runner.py` | dist 后端 `hccl`(NPU)/`nccl`(CUDA)；全部设备 API 走抽象；`tcp://localhost:12345` 固定端口（多容器同跑可能冲突，必要时改） |
| `layers/attention.py` | **flash prefill 在 NPU 上用 host 侧 pad 到 BLOCK_M 整数倍再跑原 triton 内核**（见 §5），结果与不 pad 逐位一致；`MYVLLM_FLASH_TORCH_FALLBACK=1` 可强制走 torch 参考实现 |
| `layers/sampler.py` | 原地除法 `logits /= temp` 改非原地（编译图内对 inference 张量 inplace 在 NPU 上直接报错，CUDA 也受益） |
| `main.py` | `resolve_model_dir()` 支持离线本地权重（transformers 5.x 兼容） |
| `benchmark_*.py` | 设备选择/事件/计时走抽象；引擎间显存释放（atexit 绑定的引擎对象不会自动 GC） |

### 跑 main.py 的完整命令（NPU 2–7 选空闲卡）

```bash
cd /home/qyh/MinivLLM
export HOME=/home/qyh http_proxy=http://127.0.0.1:7898 https_proxy=http://127.0.0.1:7898
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/home/qyh/huggingface/Qwen3-0.6B
export ASCEND_RT_VISIBLE_DEVICES=2   # 空闲卡号；引擎内部固定用 npu:0（映射到这张卡）
python3 main.py
```

---

## 5. Triton 内核在 NPU 上的状态（已实测）

**BLOCK_M/BLOCK_N 分块说明**：M×N 分块是 Flash Attention 论文的核心算法（online softmax 按块处理），不是 CUDA 特有——Ascend 910B 同样需要：BLOCK_M×BLOCK_N tile 映射到 AI Core 的 UB（~192KB），`tl.dot` 走 Cube 单元（最小 16×16，bf16 全速）。CUDA 的"特权"只是能用谓词 store 优雅处理长度不齐的**部分块**。

| 内核 | NPU 结果 | 说明 |
|---|---|---|
| `store_kvcache_kernel` | ✅ 正确 | 全 lane grid，无部分块问题 |
| `flash_attention_varlen_kernel` | ✅ 已修复（host 侧 pad） | **问题**：序列长非 BLOCK_M 整数倍时 triton_ascend 对 masked lane 的代码生成有缺陷，异步越界写污染其他张量（positions 变成垃圾值 → CANN 索引断言 → 引擎必崩，5/5 复现）。**修复**：NPU 路径在 host 侧把每条序列 pad 到 BLOCK_M 整数倍（`_pad_varlen_to_blocks`），内核永远只见完整块；pad 行被因果掩码排除，结果逐位一致（fp32 maxdiff 1e-6）。引擎连续 3 次运行零异常，prefill 22→370 tok/s（torch 兜底约 11）。CUDA 路径完全不动；`MYVLLM_FLASH_TORCH_FALLBACK=1` 可强制 torch 参考实现 |
| `paged_attention_decode_kernel` | ✅ 正确 | 引擎 decode 数百步验证通过；grid 全 lane 无 masked store，无此问题 |

冒烟测试脚本：`script/test_triton_npu.py`（fp32/bf16 数值对照 torch 参考）。**教训：参考实现有坑——`torch.tril` 置 0 后 softmax 会把未来位置当有效权重，必须用 `-inf` 掩码或按 token 切片。**

---

## 6. 已知问题 / 待办

- [ ] **性能**：NPU 上 prefill 走 padded triton（~22–370 tok/s 波动），decode triton ~20 tok/s（3 序列）/ ~9 tok/s（1 序列）。后续优化点：模型统一 bf16（当前权重经 `copy_` 后实际 fp32，显存占用 ~57GB KV 缓存）、graph capture（`torch.npu.graph` 已接通但 enforce_eager=True 未走）、flash 内核的 tl.dot 用 bf16 输入提 Cube 利用率
- [ ] 多卡（world_size>1）未验证；HCCL 已接线，注意 `tcp://localhost:12345` 端口冲突
- [ ] `layers/*.py` 与 `models/qwen3.py` 的 `__main__` 自测块仍是 `.cuda()` 写法（仅直接运行该文件时触发，不影响引擎）
- [x] **benchmark 三件套 NPU 实测通过**（2026-08-29）：
  - `benchmark_decoding`：四实现全部 correct，Triton(old) decode 内核比 Naive PyTorch 快 5–9x
  - `benchmark_prefilling`：三实现均跑通（NPU 上 flash 列为 torch 兜底）
  - `benchmark_tps` 结果：minivllm **17.7 tps** vs vLLM **327.9 tps** vs transformers **32.8 tps**（fp32 + eager + torch 兜底 vs bf16 + 优化内核，差距即优化空间）
  - benchmark 运行需要的环境：`PYTHONPATH=src`（没有 uv 装包）、`VLLM_WORKER_MULTIPROC_METHOD=spawn`（torch_npu 不允许 fork 子进程再初始化）、`source /usr/local/Ascend/ascend-toolkit/set_env.sh`（vllm worker 需要 CANN 的 `acl` 绑定）、`pip install matplotlib accelerate`
- [ ] `capture_cudagraph`（enforce_eager=False）未在 NPU 实测

---

## 7. 常用命令速查

```bash
npu-smi info                                   # NPU 状态（8 卡）
docker exec -it minivllm-a2 bash               # 进容器
# 容器内：
export HOME=/home/qyh http_proxy=http://127.0.0.1:7898 https_proxy=http://127.0.0.1:7898
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/home/qyh/huggingface/Qwen3-0.6B
cd /home/qyh/MinivLLM
python3 script/test_triton_npu.py              # 内核冒烟测试（npu:2）
export ASCEND_RT_VISIBLE_DEVICES=2 && python3 main.py   # 端到端推理（main.py 自带 src 路径）
export PYTHONPATH=/home/qyh/MinivLLM/src        # benchmark 需要（它们不像 main.py 有 sys.path 插入）
python3 benchmark_decoding.py --batch-sizes 1 4 --seq-lens 64 128 --iters 10 --warmup 2
python3 benchmark_prefilling.py
```

---

## 8. 当前进度（2026-08-29）

- [x] 容器 `minivllm-a2` 创建，环境验证（8 卡可见）
- [x] 依赖补齐（xxhash、pytest）
- [x] 双后端设备抽象（utils/device.py）+ model_runner/benchmark 接入
- [x] `@torch.compile` 条件化（utils/compile.py，4 处）
- [x] flash 内核 NPU 越界写定位 + torch 兜底（隔离复现 + 内核二分定位）
- [x] sampler 原地操作修复
- [x] main.py 离线权重兼容（resolve_model_dir）
- [x] **main.py 端到端跑通**：3 条 prompt 生成连贯文本，exit=0
- [ ] benchmark 三件套 NPU 实测（已适配，未跑）
- [ ] 性能优化（见 §6）