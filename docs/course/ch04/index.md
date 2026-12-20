# 第 4 章 注意力、block 与整模型反向

第 3 章结束时，`Parameter`、`Linear`/`Embedding`/`LayerNorm`/`GELU` 的反向和稳定的 softmax 交叉熵已经能工作，`gradcheck.py` 能在 float64 下检查解析梯度；但这些都是层级的零件。真正 `TinyGPT` 里的注意力、block 和整模型还没有反向传播，第 3 章的 toy stack 也不包含注意力、残差和绑定输出。

第 4 章把手写反向补到真实模型上：先完成因果多头自注意力的反向，再从最后一个 block 一路回传到 token/position embedding，最后用有限差分和因果性检查验收。模型结构、分词器、配置和初始化都不变；这一章不训练，没有优化器、训练循环、真实语料或损失曲线，验收标准是形状、数值正确性、接口契约和可复现性。

## 本章目标

- 能写出因果多头自注意力的反向传播：复用第 3 章矩阵乘法反向得到 `dA`/`dV`，推出 softmax 的向量—雅可比乘积 `dS`、mask 位置零梯度，以及缩放、`dQ`/`dK`、拆头/拼头、`out_proj` 和 Q/K/V 投影。
- 能写出 `TransformerBlock.backward`：Pre-LN、两条残差路径和 MLP 的 `up`/GELU/`down`。
- 能写出 `TinyGPT.backward`：final norm、绑定输出头，以及输入查表与输出投影共享同一张嵌入表时的梯度累加。
- 能保持 `MultiHeadSelfAttention.forward`、`TransformerBlock.forward` 的 `(output, cache)` 返回契约，并解释 `TinyGPT.forward` 为什么仍只返回 logits、反向怎样使用内部缓存。
- 能用 tiny config 做 block/整模型梯度检查，并用专门测试检查绑定权重、缓存生命周期和模型级因果性。
- 前向只做一页回顾，不重讲第 1 章的 Q/K/V、缩放和 mask；不提前写第 5 章优化器和第 6 章训练循环。

## 前置与交接

- 前置：第 3 章 `ch03/end`。已有 `Parameter`、`Linear`/`Embedding`/`LayerNorm`/`GELU` 的反向、稳定交叉熵、`gradcheck.py`、tokenizer 和 113 个通过的测试。
- 交接：`ch04/end` 是第 5 章起点；模型已经可以完整反向，但还没有优化器和训练循环。
- 不缩放：最终维度留到第 8 章；不接真实语料；不做训练循环。

## 本章流程

第 4 章从第 3 章的层反向接手，沿真实 `TinyGPT` 的计算图从中间向两端补齐：

```text
正向：token_ids → token/position embedding → block 1..N（norm1 → attention → 残差 → norm2 → MLP → 残差）→ final_norm → hidden @ token_embedding.weightᵀ → logits
反向：grad_logits → 绑定输出头（d_final_hidden、dE_out）→ final_norm → block N..1 → token/position embedding → Parameter.grad
```

4.1 先截取 attention 中的 `O = A V` 与 softmax/mask；4.2 向左接到缩放、`Q`/`K` 和四个线性投影；4.3 固定 cache 的键、形状和清理规则，供 4.4/4.5 使用；4.4 把 attention 放回 Pre-LN block，接上残差和 MLP；4.5 把 block 循环、final norm、绑定输出头和输入/位置 embedding 接成整模型；4.6 用有限差分、因果性测试和回归测试验收。缩放只在 4.2 讲一次；4.3 必须排在 4.4/4.5 之前，避免后两节猜缓存契约。

本章是机制章，不做训练：没有 `stage4.py`、`train_stage.py`、`architecture-4.N` 或 `loss-4.N`。每节的固定样例、形状和数值检查见下面的“固定配置与测试基线”；图只有机制图。

## 小节清单

|小节|标题|这一节做什么|
|---|---|---|
|4.1|[注意力反向：softmax 与 mask](4.1.md)|`dA`/`dV`、softmax 向量雅可比、`dS`、mask 位置零梯度；不包含缩放和多头合并|
|4.2|缩放、多头与 Q/K/V 输出投影|4.1 的 `dS` 除以 `sqrt(d_head)` 得到对原始 `QKᵀ` 的梯度，再写 `dQ`/`dK`、拆头/拼头、`out_proj` 和 Q/K/V 投影的反向|
|4.3|缓存、形状与接口|`(output, cache)` 契约、`TinyGPT` 内部缓存、缓存生命周期、`[T]`/`[B,T]` 兼容|
|4.4|残差与 Pre-LN 的 block 反向|两条残差路径、`norm1`/`norm2`、MLP 的 up/GELU/down|
|4.5|整模型反向与绑定权重|final norm、输出头、token/position embedding 的梯度累加、未出现 token 的梯度|
|4.6|有限差分、因果性与交接|注意力、block、整模型的梯度检查；模型因果性；全章验收和第 5 章交接|

4.3 必须放在 4.4/4.5 之前：block 和整模型的 `backward` 都依赖 cache 的键、形状和清理规则。4.1 与 4.2 的缩放只归 4.2 负责，4.1 不重复。

小节页面随写作进度上线；4.1 已上线。

## 固定配置与测试基线

- 第 1 章小配置：`GPTConfig(vocab_size=68, d_model=16, n_layers=2, n_heads=2, d_ff=32, max_seq_len=16)`，5,824 个参数；词表 512 时 12,928 个参数。第 4 章保留这些前向回归。
- 第 4 章 tiny config：`GPTConfig(vocab_size=7, d_model=4, n_layers=2, n_heads=2, d_ff=8, max_seq_len=4)`，`B=2, T=3`，`float64`；全模型 396 个参数（2 个 block 各 172，token/position embedding 28/16，final norm 8）。block 单元测试可用 1 层同宽度配置。
- attention 单元测试：`d_model=8, n_heads=2, head_dim=4, B=2, T=3`，另加 `[T, C]` 单条序列用例。
- 既有 `ch01`/`ch02`/`ch03` 测试必须继续通过；不放宽原来的 `atol/rtol`。

## 接口与缓存契约

- `MultiHeadSelfAttention.forward(inputs) -> (output, cache)`，`cache` 键为 `q/k/v/weights`；有批次维时形状为 `[B,H,T,D]`/`[B,H,T,T]`，无批次维时去掉 `B`。`forward` 同时保存 `self._cache`。
- `TransformerBlock.forward(inputs) -> (output, cache)`，`cache` 键为 `norm1`、`attention`、`hidden1`、`norm2`、`mlp`；`forward` 同时保存 `self._cache`。
- `TinyGPT.forward(token_ids)` 仍返回 logits（保持第 1–3 章 API）；内部保存 `self._cache = {"blocks": [...], "final_hidden": ...}`。需要检查顶层缓存时使用 `TinyGPT.forward_with_cache(token_ids) -> (logits, cache)`，它不改变 `forward` 的返回类型。
- `MultiHeadSelfAttention.backward(grad_output) -> d_inputs`；`TransformerBlock.backward(grad_output) -> d_inputs`；`TinyGPT.backward(grad_logits) -> None`。三者都需要最近一次 forward 的缓存，形状不符或未先调用 forward 时抛 `ValueError`/`RuntimeError`；`finally` 清理本轮缓存。
- `Linear`/`LayerNorm`/`GELU` 的既有单槽缓存在 block/model 反向时继续使用；不要在调用子层 `backward` 前清掉它们。`MLP` 不新增独立 cache，block 使用 `mlp.down`、`mlp.gelu`、`mlp.up` 的既有缓存。
- **绑定输出头**：没有独立 `output` Linear；`TinyGPT.forward` 用 `hidden @ token_embedding.weight.value.T`。`parameters()` 只返回一次 `token_embedding.weight`。`TinyGPT.backward` 要把输出头梯度 `dE_out = final_hidden_flat.T @ grad_logits_flat` 加到 `token_embedding.weight.grad`，再让输入查表 `Embedding.backward` 继续累加；不能覆盖。
- **position embedding**：前向用 `[T]` 位置查表并广播到 `[B,T,C]`；反向若有批次维，先把位置梯度对 `B` 求和，再调用 `position_embedding.backward`，因为缓存的 indices 是 `[T]`。
- **因果性**：mask 的严格上三角在 `dS` 中必须为 0；模型级测试改未来 token 后，只允许未来位置的 logits 变化。

## 涉及代码

```text
ch04/
├── README.md                 # 交接总览、阅读顺序、验收
├── sections/                 # 4.1.md–4.6.md 逐节写作计划
├── start/                    # 已建：从 ch03/end 裁剪；backward 空壳 + 3 个红测试
└── end/                      # 4.1 已完成：softmax/context backward helper 与测试；4.2–4.6 待补
```

- 复制后删除第 3 章专用内容：`stage2.py`、`next_token.py`、`loss_report.py`、`scripts/train_stage.py`、`scripts/show_gradients.py`、`scripts/render_stage_figures.py`、`scripts/loss_report.py`、`tests/test_stage_training.py`、`tests/test_loss_report.py`、`test_manual_gradients.py` 的 toy-stack 部分。
- 修改：`src/llm101/attention.py`、`src/llm101/model.py`；新增 `tests/test_attention_backward.py`、`test_block_backward.py`、`test_model_backward.py`（可再拆 cache/因果性测试）。
- 复用：`Linear`、`LayerNorm`、`GELU`、`Embedding`、`Parameter`、`gradcheck.py`、tokenizer、`samples/`。
- 不新增：优化器、训练循环、真实语料、stage 训练脚本。

## 涉及图

第 4 章是机制章，**不做 stage 训练，不生成 `architecture-4.N`/`loss-4.N`**；只画机制图，放在 `docs/assets/ch04/`，按 `docs/figures.md` 和 `llm101-figure-review` 在 1400/700/390 审核：

- `01-attention-backward.svg`：scores → causal mask → softmax → `dA`/`dV`/`dS`；
- `multihead-backward.svg`：拆头 → 缩放/打分 → `dQ`/`dK` → 拼头 → `out_proj`；
- `block-backward.svg`：Pre-LN block 的 attention、MLP、两条残差路径；
- `tied-output.svg`：`token_embedding.weight` 同时接收输入查表和输出头的梯度；
- `cache-contract.svg`（可选）：attention/block/TinyGPT 的 cache 键与形状。

图号按页面出现顺序编排（如 `图 4.1-1`）；不重画第 1 章的前向图，必要时引用旧图并说明差异。

## 本章验收

- `cd ch04/end && uv run pytest -q` 全绿；`ch03/end` 113 passed、`ch02/end` 73 passed、`ch01/end` 39 passed、根目录测试无回归。
- 注意力所有参数和输入（含 mask、缩放、Q/K/V、`out_proj`）的解析梯度与 float64 有限差分一致。
- block/整模型在 tiny config 上的解析梯度与有限差分一致；明确记录是全参数检查还是抽样，以及容差。
- 未出现在输入里的 token，其 `token_embedding.weight` 对应行只从输出头得到梯度；输入中出现过的行同时包含两侧贡献。
- 改未来 token 不改变过去位置输出；第 1 章 attention 因果性测试和模型级因果性测试都通过。
- 缓存测试覆盖：未 forward 直接 backward 报错；两次 forward 后 backward 使用最近一次；反向结束后缓存清空；形状错误报错。
- `[T]` 和 `[B,T]` 输入都通过；`TinyGPT.forward` 仍返回 logits，`forward_with_cache` 返回 `(logits, cache)`。
- `uv run mkdocs build --strict` 通过；图按 1400/700/390 审核。

## 本章的实现取舍

- **手写反向，不用 autograd**：与第 3 章一致，所有公式和梯度累加都显式写出；PyTorch 的 autograd 只在第 3 章扩展阅读里作为生产实践说明，本章不引入。
- **显式 cache，不保存计算图**：`Linear`/`LayerNorm`/`GELU` 的单槽缓存和 attention/block/model 的 `self._cache` 让每一步反向都能对应一次前向；这是教学版本，生产框架用计算图和 autograd。缓存规则由 4.3 统一固定。
- **小配置做完整数值检查**：tiny config 只有 396 个参数，便于对整模型做 float64 中心差分；真实规模、初始化和训练效率留到第 8–10 章。本章保留第 1 章小配置的前向回归。
- **不做推理优化**：这里的 cache 是前向中间量，不是第 9 章的 KV cache；不做 padding、融合算子、dropout 或并行实现。先把梯度链路讲清楚，复杂方案后移。
- **不提前写优化器和训练循环**：4.6 只交接“已有完整梯度、还没有优化器”；SGD/AdamW 在第 5 章，训练循环在第 6 章。

## 本章不做什么

- 不缩放模型（第 8 章）。
- 不实现优化器（第 5 章）、不跑训练循环（第 6 章）。
- 不接真实语料，不做 KV cache、padding 或生成。
- 不改变 tokenizer、samples、`GPTConfig` 字段或第 1 章前向数值。
