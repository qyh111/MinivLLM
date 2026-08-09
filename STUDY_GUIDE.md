# MinivLLM 学习路线与练手特性清单

本文档分三部分：
1. **快速运行** — 怎么把项目跑起来、uv 怎么用。
2. **学习路线** — 怎么读这份代码最有效。
3. **练手特性清单** — 现有实现到哪为止、可以往上加什么（含投机解码、异步调度等），按难度分级，每个都给出改动点与验证方法。

> 前置环境已在本机配好（均持久化在 `~/.bashrc`，新开终端自动生效）：
> - `uv` 装在 `~/.local/bin/uv`
> - 缓存重定向到 D 盘：`UV_CACHE_DIR=/mnt/d/minivllm/cache/uv`、`HF_HOME=/mnt/d/minivllm/cache/huggingface`、`HF_ENDPOINT=https://hf-mirror.com`
> - `CC=gcc`（triton 首次编译 C 扩展需要，已装 `build-essential`）
> - 模型已下载到本地 `/mnt/d/minivllm/models/Qwen3-0.6B/`，`main.py:21` 的 `model_name_or_path` 已指向该路径，**不联网**

---

## 零、快速运行

### 0.1 跑起来

```bash
# 1. 进项目目录
cd /mnt/d/minivllm/code/MinivLLM

# 2. 跑主推理 demo（Qwen3-0.6B + 批处理 + paged attention + 温度采样）
uv run python main.py

# 3. 跑两个 attention benchmark
uv run python benchmark_prefilling.py   # prefill 三种 attention 对比
uv run python benchmark_decoding.py     # decode 三种实现对比
```

`main.py` 会用随机/加载的权重对 3 个 prompt 生成最多 256 token，并在终端打印 token/sec 和每个 prompt 的补全结果。看到 "Prompt: ... Completion: ..." 就说明跑通了。

### 0.2 uv 常用命令速查

`uv run python xxx.py` 会自动用项目 `.venv`（Python 3.11）执行，**不需要手动 `activate`**。

| 命令 | 作用 |
|---|---|
| `uv sync` | 按 `pyproject.toml` + `uv.lock` 同步依赖到 `.venv`（首次安装用，已跑过） |
| `uv run python X.py` | 用 .venv 跑脚本（**日常就用这个**） |
| `uv run python` | 进 .venv 的交互式 Python |
| `uv add 包名` | 加新依赖（自动更新 `pyproject.toml` 和 `uv.lock`） |
| `uv remove 包名` | 删依赖 |
| `uv lock` | 只重新解析并更新锁文件，不安装 |
| `uv pip list` | 查看已装包（只读） |
| `uv pip install 包名` | 临时装包到 .venv（不写进 `pyproject.toml`） |

### 0.3 注意事项

- **不要 `source .venv/bin/activate`**：`uv run` 已自动处理虚拟环境，手动 activate 反而可能干扰。
- **换模型**：改 `main.py` 里 `config` 的 `model_name_or_path`。若指向 HuggingFace 仓库名（如 `Qwen/Qwen3-0.6B`），会走 `hf-mirror.com` 下载；若已下载到本地，填本地绝对路径最快（loader.py 会优先用本地路径）。
- **多 GPU**：把 `main.py` config 里 `world_size` 改成 >1（本机单卡 RTX 4060 Ti，保持 1）。
- **报 `Failed to find C compiler`**：triton 编译缓存被清时会复发，确认 `echo $CC` 输出 `gcc`。首次编译完成后会缓存在 `~/.triton/`，之后不用再编译。
- **缓存位置**：`uv` 包缓存在 `/mnt/d/minivllm/cache/uv`，HF 模型缓存在 `/mnt/d/minivllm/cache/huggingface`（都在 D 盘，不占 C 盘）。
- **`.venv` 占 D 盘约 4GB**：D 盘 drvfs 不支持 reflink，`.venv` 用普通拷贝，删除时 `rm -rf .venv` 后重新 `uv sync` 可重建。

---

## 一、推荐学习路线

核心思路：**自底向上**（Layers → Model → Sequence/Block → ModelRunner → Scheduler → LLMEngine），每读完一层就用对应的 benchmark / main.py 跑一次，确认理解。配套资料：
- `HowToApproachvLLM.md`（988 行分步教程，每步带 benchmark 数据）
- D 盘根目录 9 个 PDF（逐模块图解笔记）
- B 站配套视频（`HowToApproachvLLM.md:11` 有链接）

### Step 1 — Layers（`src/myvllm/layers/`）
按这个顺序读，每个都对照 `HowToApproachvLLM.md` 的对应小节：

| 顺序 | 文件 | 重点 |
|---|---|---|
| 1 | `activation.py` | SiLU/GELU；顺带学 `torch.compile` 的 benchmark 套路（warmup + cuda.synchronize 计时） |
| 2 | `layernorm.py` | RMSNorm（无均值中心）；残差路径写法 |
| 3 | `linear.py` | **张量并行的核心**：`ColumnParallelLinear`（按输出列切，含 QKV 合并）、`RowParallelLinear`（按输入行切）、`MergedColumnParallelLinear`（gate/up 合并）。这是理解 vLLM TP 的钥匙 |
| 4 | `embedding_head.py` | `VocabParallelEmbedding`（词表按 rank 切）+ `ParallelLMHead` |
| 5 | `rotary_embedding.py` | RoPE 的 apply 逻辑 |
| 6 | `attention.py` | **全书最重要文件**。三个 Triton kernel：`store_kvcache_kernel`、`flash_attention_varlen_kernel`（prefill，online-softmax）、`paged_attention_decode_kernel`（decode，读 block_tables） |

> 读 `attention.py` 前建议先跑 `benchmark_prefilling.py` 和 `benchmark_decoding.py`，看三种实现的输出/耗时对比，再回过头读 kernel 就有画面感了。

### Step 2 — Model（`src/myvllm/models/`）
- `qwen3.py`：用 Step 1 的层拼出完整模型，重点看 `Qwen3ForCausalLM` 的 forward 和 QKV/gate-up 权重布局如何对应 `loader.py` 的合并逻辑。
- `llama.py`：对照看，理解通用性。

### Step 3 — Sequence / Block / BlockManager（`src/myvllm/engine/`）
- `sequence.py`：`Sequence` 状态机（`WAITING/RUNNING/FINISHED`）、`block_table`、`num_cached_tokens`。
- `block_manager.py`：**分页 KV cache 的核心**。重点读 `allocate`（含 prefix hash）、`append`、`can_append`、`preempt`。注意第 62–73 行注释明确写了跨序列复用**还没启用**的原因——这是练手点 L2-A。

### Step 4 — ModelRunner（`src/myvllm/engine/model_runner.py`，457 行）
按方法顺序读：`__init__` → `warmup_model`/`allocate_kv_cache`（KV 池布局）→ `prepare_prefill`/`prepare_decode`（数据组装，含 cu_seqlens、block_tables）→ `run_model` → `capture_cudagraph` → `loop`/`call`（多进程 shared-memory RPC）。重点：
- `prepare_prefill:265` 和 `prepare_decode:318` 看清楚 prefill 和 decode 喂给 attention 的张量形状差别。
- `capture_cudagraph:406` 看 CUDA Graph 怎么捕获固定 shape 的 decode step（main.py 里 `enforce_eager=True` 关掉了它）。
- `loop:162` + `call:174` + `write_shm:134` 是 rank0↔worker 的同步 RPC，**这是同步调用的根源**，异步调度（L3-B）要改这里。

### Step 5 — Scheduler（`src/myvllm/engine/scheduler.py`，118 行）
全读。重点：
- `schedule:35` 的双队列逻辑：先从 `waiting` 拉 prefill，拉不动再从 `running` 拉 decode，**一次只返回 prefill 或 decode 其一**（`is_prefill` bool）——这就是没有 chunked prefill 的原因。
- `preempt:96`：重计算式抢占（deallocate 后塞回 waiting），不是 swap。
- 第 80–91 行的 "no progress" 保护：调度器死锁检测，读它能理解边界条件。

### Step 6 — LLMEngine（`src/myvllm/engine/llm_engine.py`，112 行）
- `step:68`：`schedule → run → postprocess` 三步串行，**整个引擎是同步的**。
- `generate:95`：阻塞式，所有序列跑完才返回——没有流式输出（练手点 L1-B）。

### 跑通验证
```bash
uv run python main.py                 # 完整 pipeline，看 token/sec
uv run python benchmark_prefilling.py # 三种 attention 对比
uv run python benchmark_decoding.py   # 三种 decode 对比
```

---

## 二、现有实现边界（已实现 ✓ / 留了坑 ✗）

| 模块 | 现状 |
|---|---|
| 张量并行（TP） | ✓ `world_size>1` 多进程 + NCCL（`llm_engine.py:29`） |
| Paged KV cache | ✓ 分块 + ref_count + free list（`block_manager.py`） |
| Flash Attention（prefill） | ✓ Triton online-softmax 变长版（`attention.py:112`） |
| Paged Attention（decode） | ✓ Triton，读 block_tables（`attention.py:284`） |
| Continuous batching | ✓ 部分——waiting/running 双队列，但一次只 prefill 或 decode |
| 抢占 | ✓ 重计算式 preempt（`scheduler.py:96`） |
| Prefix caching（hash） | ✓ 计算并存储了 hash；✗ **跨序列复用未启用**（`block_manager.py:62` 注释） |
| CUDA Graph | ✓ 捕获逻辑在（`model_runner.py:406`）；main.py 默认 `enforce_eager=True` |
| 采样 | ✓ 仅 temperature（`sampler.py` 只有 18 行） |
| 异步调度 | ✗ `step` 全串行 |
| Chunked prefill | ✗ 长 prompt 整块 prefill |
| 投机解码 | ✗ 无 |
| 量化 / LoRA / API server / 流式输出 | ✗ 全无 |

---

## 三、练手特性清单（按难度分级）

每个特性给出：**动机 → 改动点 → 难点 → 验证**。建议按 L1 → L2 → L3 顺序做，后面的依赖前面的。

### L1 — 入门（改动小，1 个文件为主）

#### L1-A：完善采样（top-p / top-k / penalty）
- **动机**：`sampler.py` 只有 18 行，只做 temperature。vLLM 标配的 top-p/top-k、repetition penalty 都没有。
- **改动点**：`src/myvllm/layers/sampler.py` + `sampling_parameters.py`（加字段）+ `model_runner.py:prepare_sample:346`（传参）。
- **难点**：无，纯 PyTorch 算子。注意在 CUDA 上做，避免 CPU 往返。
- **验证**：`main.py` 把 `temperature` 改 0（贪心）跑一次作基准，再开 top-p=0.9 看输出多样性变化。

#### L1-B：流式输出（streaming）
- **动机**：`llm_engine.py:generate:95` 阻塞到全部完成才返回，无法边生成边返回。
- **改动点**：`llm_engine.py` 加 `generate_stream` 生成器，在 `step` 循环里 yield 每个序列新出的 token；`main.py` 加一个流式调用示例。
- **难点**：yield 的粒度（按 step 还是按 token），以及finished 序列的收尾。
- **验证**：写个 prompt，肉眼看到 token 逐个吐出。

#### L1-C：OpenAI 兼容 API server
- **动机**：vLLM 的 `/v1/chat/completions` 接口，方便接上游应用。
- **改动点**：新增 `server.py`，用 `fastapi` + `uvicorn`（已在 .venv 里）包 `LLMEngine.generate`。复用 `main.py` 的 chat template 处理。
- **难点**：并发请求要进同一个 engine 队列（当前 `generate` 一次占满），可先用串行 + 排队。
- **验证**：`curl` 发请求拿到 JSON 流。

---

### L2 — 中级（跨文件，需理解 attention kernel）

#### L2-A：真正启用 Prefix Caching 跨序列复用 ★强烈推荐
- **动机**：`block_manager.py:62` 注释明确写了：hash 已算好但跨序列复用没开，原因是 prefill 的 Triton kernel 不读 `block_tables`、RoPE 位置从 `cu_seqlens_q` 推导没加 `num_cached_tokens` offset。
- **改动点**：
  1. `attention.py:flash_attention_varlen_kernel` / `flash_attention_prefill:212`：支持 `cu_seqlens_q != cu_seqlens_k`，即 q 短于 k（已缓存部分不重算）。
  2. `model_runner.py:prepare_prefill:265`：用 `seq.num_cached_tokens` 跳过已缓存 block，构造 `block_tables` 传给 kernel。
  3. `qwen3.py` / `rotary_embedding.py`：RoPE 位置加上 `num_cached_tokens` 偏移。
  4. `block_manager.py:_deallocate_block:59`：去掉清空 `token_ids` 那行，让 freed block 留在 cache 里可被复用（注释第 62–73 行就是讲这个）。
- **难点**：paged prefill kernel 是重头戏——decode 的 paged kernel 已有可参考（`attention.py:284`），把它的 block_tables 读取逻辑搬到 prefill 的 varlen flash kernel 上。
- **验证**：构造两个共享长前缀的 prompt（如相同 system prompt + 不同问题），测第二个的 prefill token/sec 应明显上升，KV 重复块不再重算。

#### L2-B：Chunked Prefill（长 prompt 分块）
- **动机**：`scheduler.py:42` 现在 prefill 要求 `len(seq) + current <= max_num_batched_tokens`，超了就 break，长 prompt 会被卡住或和 decode 互斥。
- **改动点**：`scheduler.py:schedule:35` 改为允许一个 prefill 序列只取一段 token（chunk），剩余留下次；同一步里 prefill chunk 和 decode 可以混批（`is_prefill` 从 bool 变成 per-seq 标志）。`model_runner.py:prepare_prefill` 要处理部分 token 的位置和 attention mask。
- **难点**：混批时 prefill（varlen）和 decode（paged）两种 kernel 在一次 forward 里共存，vLLM 的解法是把 decode 的 q 也当成 varlen 的一截统一处理。
- **验证**：给一个超过 `max_num_batched_tokens` 的长 prompt，能正常生成；同时 decode 请求不被长 prompt 饿死。

#### L2-C：量化推理（INT8 / FP8 / AWQ）
- **动机**：当前权重全 FP16/BF16，4060 Ti 16G 跑大模型吃力。
- **改动点**：`loader.py` 加权重量化反量化；`linear.py` 加量化 matmul kernel（或用 `torchao` / `bitsandbytes`）。
- **难点**：要和 TP 兼容（分片后再量化）；性能不能比 FP16 慢太多。
- **验证**：同一个 Qwen3-0.6B，FP16 vs INT8 的显存占用和 token/sec 对比。

---

### L3 — 高级（架构级改动）

#### L3-A：异步调度（CPU/GPU overlap） ★vLLM 的灵魂特性
- **动机**：`llm_engine.py:step:68` 是 `schedule → run → postprocess` 全串行。GPU 跑 model 时 CPU 空闲，浪费一次调度窗口。vLLM 用 async engine 让下一批的 schedule/postprocess 和当前批的 GPU 计算 overlap。
- **改动点**：
  1. 把 `step` 拆成 `schedule_step`（CPU，产 token_ids 输入）和 `run_step`（GPU，产输出）两条流水线。
  2. `model_runner.py:loop:162` / `call:174` 的同步 RPC 改成双缓冲：rank0 把下一批的输入写进 shm 的同时，worker 还在算当前批。
  3. `scheduler.py` 的 `schedule()` 和 `postprocess()` 要能对**不同的序列集**并发操作（当前批 vs 下一批）。
- **难点**：序约束——postprocess 依赖上一批 GPU 输出，schedule 依赖 postprocess 释放的 block。需要用两套序列引用（current_batch / next_batch）+ 事件同步。多进程共享内存的同步是细节深坑。
- **验证**：写个脚本统计 `step` 的 GPU 利用率（`nvidia-smi dmon`），开异步后 GPU 占空比应明显下降；decode token/sec 提升。

#### L3-B：投机解码（Speculative Decoding） ★你提到的
- **动机**：decode 阶段每次只算 1 个 token，GPU 利用率极低（4060 Ti 上 70 token/sec 远低于算力）。用一个小的 draft 模型猜 k 个 token，大模型一次 verify，命中就吃 k 个、不命中回退——等价吞吐能翻倍。
- **改动点**：
  1. 新增 draft 模型（如 Qwen3-0.6B 当 draft，再加个更大的 target；或用 n-gram 草稿免模型）。
  2. `scheduler.py` 加 draft 生成 + target verify 两阶段调度。
  3. `model_runner.py:run:386` 改：target 一次 forward 吃 draft_tokens + 1 个 token，出 logits 后做 token-level reject sampling。
  4. `attention.py`：verify 阶段是变长 prefill（k 个 q 对 k+1 个 k/v），可复用 flash kernel。
- **难点**：accept 长度分布决定收益，draft 太准反而限制、太不准白算；实现上 block 管理要在 verify 后回滚未接受的 token 块。
- **验证**：同 prompt 对比 vanilla decode vs spec decode 的 token/sec 和输出一致性（贪心下应完全一致）。

#### L3-C：prefix caching + chunked prefill + 异步 三合一
- 三个 L2/L3 特性组合后才是完整的现代 vLLM 调度栈。做完 L2-A、L2-B、L3-A 后，把它们叠加调试是终极练手。

---

## 四、建议的实施顺序

```
L1-A 采样  →  L1-B 流式  →  L1-C server        （热身，熟悉 engine 数据流）
        ↓
L2-A prefix caching  →  L2-B chunked prefill   （吃透 attention kernel + scheduler）
        ↓
L3-A 异步调度  →  L3-B 投机解码                （架构级，回报最大）
```

每个特性做完都回归跑一遍 `main.py` 和两个 benchmark，确保没破坏现有正确性。`tests/` 下有 `scheduler_tests.md`，调度改动后优先看那边的用例。
