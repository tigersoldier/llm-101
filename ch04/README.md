# 第 4 章 注意力、block 与整模型反向

第 3 章结束时，`Parameter`、`Linear`/`Embedding`/`LayerNorm`/`GELU` 的反向和稳定交叉熵已经完成，模型仍然只有前向计算。第 4 章只做一件事：把真实 `TinyGPT` 的注意力、Pre-LN block 和整模型反向补齐，并用有限差分、因果性和缓存契约验收。模型结构、分词器、配置和初始化都不变；本章不训练，不引入优化器、训练循环、真实语料或损失曲线。

状态：**4.1 已完成；4.2–4.6 仍为计划**。正文见 `docs/course/ch04/4.1.md`；本目录和 `docs/course/ch04/index.md` 继续作为后续小节的入口。

## 接手状态

- 前置：`ch03/end`。已有 `Parameter`、`Linear`/`Embedding`/`LayerNorm`/`GELU` 的 `forward`/`backward`、稳定 `softmax_cross_entropy`、`gradcheck.py`、tokenizer、`samples/` 和 113 个通过的测试。
- 当前 `ch03/end/src/llm101/model.py` 已有 `GPTConfig`、`MLP`、`TransformerBlock`、`TinyGPT` 的**前向**；`attention.py` 已有 `MultiHeadSelfAttention` 的**前向**。第 4 章只补反向和 cache/接口契约。
- `ch03/end` 的 `stage2.py`、stage 脚本、stage artifacts 是第 3 章 toy stack 的内容，**不进入第 4 章**。
- 目标：完成 `MultiHeadSelfAttention.backward`、`TransformerBlock.backward`、`TinyGPT.backward`，并用 finite difference 和因果性测试验收。
- 当前进度：4.1 已实现 `softmax_backward`、`attention_context_backward`、5 项注意力反向测试、示例脚本和图 4.1-1；`ch04/end` 为 100 passed，`ch04/start` 为 95 passed / 3 failed（预期 `TODO 4.1/4.2`、`4.4`、`4.5`）。
- 不做：缩放模型、优化器、训练循环、真实语料、KV cache、padding。

## 阅读顺序

1. `docs/course/ch04/index.md`：章节目标、修订后的小节顺序、接口/缓存契约、图计划、验收。
2. `ch04/sections/4.1.md`–`4.6.md`：逐节写作计划；先读全部六节，再开始写第一节。
3. `STYLE.md`、`docs/figures.md`、`llm101-figure-review` skill：正文和图审核标准。
4. `ch03/end/src/llm101/attention.py`、`model.py`、`layers.py`、`losses.py`、`parameters.py`、`gradcheck.py`，以及 `ch01/1.6.md`、`1.7.md`、`1.8.md` 中已经确定的 cache/shape 契约。

## 本章流程

第 4 章沿真实 `TinyGPT` 的计算图从中间向两端补齐反向：

```text
正向：token_ids → token/position embedding → block 1..N（norm1 → attention → 残差 → norm2 → MLP → 残差）→ final_norm → hidden @ token_embedding.weightᵀ → logits
反向：grad_logits → 绑定输出头（d_final_hidden、dE_out）→ final_norm → block N..1 → token/position embedding → Parameter.grad
```

4.1 先截取 `O = A V` 与 softmax/mask；4.2 接缩放、`Q`/`K` 和四个线性投影；4.3 固定 cache 的键、形状和清理规则，供 4.4/4.5 使用；4.4 把 attention 放回 Pre-LN block；4.5 把 block 循环、final norm、绑定输出头和 embedding 接成整模型；4.6 用有限差分、因果性测试和回归验收。缩放只在 4.2 讲一次；4.3 必须在 4.4/4.5 之前。本章是机制章，没有 `stage4.py`、`train_stage.py`、`architecture-4.N` 或 `loss-4.N`。

## 小节清单与每节目标

|小节|标题|一句话目标|
|---|---|---|
|4.1|注意力反向：softmax 与 mask|**已完成**：由 `O = A V` 复用第 3 章矩阵乘法反向得到 `dA`/`dV`，并推出 softmax 向量—雅可比乘积 `dS`；解释并验证因果掩码的严格上三角梯度为 0；不涉及缩放和多头合并|
|4.2|缩放、多头与 Q/K/V 输出投影|从 4.1 的 `dS` 得到对原始 `QKᵀ` 的梯度，推导 `dQ`/`dK`，完成拆头/拼头、`out_proj` 和 Q/K/V 投影的反向|
|4.3|缓存、形状与接口|固定 `(output, cache)`、`TinyGPT` 内部缓存和 `forward_with_cache` 的契约，写清缓存生命周期、错误边界和 `[T]`/`[B,T]` 形状|
|4.4|残差与 Pre-LN 的 block 反向|把 attention 放回 Pre-LN block，完成两条残差路径、`norm1`/`norm2` 和 MLP up/GELU/down 的逆序反向|
|4.5|整模型反向与绑定权重|完成 final norm、绑定输出头、block 逆序和 token/position embedding 梯度累加；验证未出现 token 的梯度和 position 批次求和|
|4.6|有限差分、因果性与交接|对 attention、block、整模型做 float64 中心差分，完成模型级因果性、缓存错误、回归验收和第 5 章交接|

## 代码边界与搭建方式

已建立：

```text
ch04/
├── README.md
├── sections/                 # 已有：4.1.md–4.6.md
├── start/                    # 已建：从 ch03/end 裁剪；backward 空壳 + 3 个红测试
└── end/                      # 4.1 已实现；4.2–4.6 继续补全
```

已从 `ch03/end` 复制 `attention.py`、`model.py`、`parameters.py`、`layers.py`、`losses.py`、`gradcheck.py`、tokenizer、`samples/`、通用测试和 `tests/data/`，并删除第 3 章专用内容：`stage2.py`、`next_token.py`、`loss_report.py`、stage 训练/渲染/检查脚本和对应测试，以及 `test_manual_gradients.py` 里的 toy-stack 测试。

`start/` 中 `attention.py`/`model.py` 的 `backward` 是 `TODO 4.x` 空壳，包含 3 个红测试（注意力反向、block 反向、整模型/绑定权重）；`end/` 继续完成后续实现。不得新增 `stage4.py`、`train_stage.py` 或损失曲线；第 4 章不训练。

## 固定契约

- **公共返回类型不变**：`MultiHeadSelfAttention.forward` 和 `TransformerBlock.forward` 仍返回 `(output, cache)`；`TinyGPT.forward(token_ids)` 仍只返回 logits，避免破坏第 1–3 章测试。需要检查顶层 cache 时使用新增的 `TinyGPT.forward_with_cache(token_ids) -> (logits, cache)`。
- **内部缓存**：`MultiHeadSelfAttention.forward`、`TransformerBlock.forward`、`TinyGPT.forward_with_cache` 都保存一份 `self._cache` 供 `backward` 使用；`backward` 只使用最近一次前向的缓存，`finally` 清空。`Linear`/`LayerNorm`/`GELU` 的既有单槽缓存仍然有效。4.1 已实现 `softmax_backward` 与 `attention_context_backward`，4.2/4.3 会把它们接进 `MultiHeadSelfAttention.backward`。
- **反向签名**：`MultiHeadSelfAttention.backward(grad_output) -> d_inputs`；`TransformerBlock.backward(grad_output) -> d_inputs`；`TinyGPT.backward(grad_logits) -> None`（token id 离散，没有 `d_token_ids`）。形状校验和“必须先 forward”的 `RuntimeError` 与第 3 章一致。
- **绑定输出头**：没有独立 `output` Linear；`TinyGPT.forward` 使用 `hidden @ token_embedding.weight.value.T`。`TinyGPT.parameters()` 只返回一次 `token_embedding.weight`；`backward` 要把输出头贡献 `dE_out` 和输入查表贡献累加到同一个 `Parameter.grad`，不能覆盖。
- **position embedding 的批次**：前向用 `[T]` 位置查表并广播到 `[B,T,C]`；反向如果输入是批量的，先把位置梯度对 `B` 求和再调用 `position_embedding.backward`，因为它缓存的 indices 是 `[T]`。
- **`[T]`/`[B,T]`**：`TinyGPT.forward` 同时支持两者；attention/block 缓存按有/无批次维保持对应形状。所有测试必须覆盖至少一个 `[T]` 和一个 `[B,T]` 例子。

## 测试基线

- 保留第 1 章 `test_structure.py`、`test_regression.py`、第 2 章 tokenizer、第 3 章参数/层/损失/梯度测试；根目录 `uv run pytest -q` 不能回归。
- 推荐 tiny config：`GPTConfig(vocab_size=7, d_model=4, n_layers=2, n_heads=2, d_ff=8, max_seq_len=4)`，`B=2,T=3`，`float64`，全模型 396 个参数；block/attention 小测试使用同一宽度和 1 层/小 `T`。具体见 `sections/4.6.md`。
- 全参数有限差分必须报告是否真的逐元素检查；若因成本只做抽样，要像第 3 章一样写清采样位置和覆盖范围。
- 新测试至少覆盖：`dA/dV/dS`、mask 零梯度、缩放、`dQ/dK`、拆头/拼头、`out_proj`、block 两条残差路径、final norm、绑定输出头的双向梯度、未出现 token 的梯度、缓存清理和模型因果性。
- 验收命令：`cd ch04/end && uv run pytest -q`；`cd ch03/end && uv run pytest -q`（113 passed）；`cd ch02/end`（73 passed）；`cd ch01/end`（39 passed）；根目录 `uv run pytest -q`；`uv run mkdocs build --strict`。

## 图计划

见 `docs/course/ch04/index.md` 的「涉及图」。第 4 章是机制章，**没有 stage 训练，不生成 `architecture-4.N`/`loss-4.N` 损失曲线**；只画机制图，按 `docs/figures.md` 和 `llm101-figure-review` 在 1400/700/390 审核。

## 写作流程

1. `ch04/start/` 和 `ch04/end/` 已建立；确认 `start/` 的 3 个红测试按 `TODO 4.1/4.2`、`TODO 4.4`、`TODO 4.5` 失败。
2. 按 4.1→4.6 写 `docs/course/ch04/4.N.md`（4.1 已完成），同时更新 `ch04/sections/4.N.md` 的状态、实际代码、测试和验收数字；每写完一节把新页面加进 `mkdocs.yml` 导航。
3. 每节写完后分别做文字 review 和图 review；图按 `docs/figures.md` 与 `llm101-figure-review` 在 1400/700/390 审核，正文按 `STYLE.md` 检查概念引入、公式、数字和指针。
4. 每节运行相关测试，最后运行全章与基线验收：`ch04/end`、`ch03/end`、`ch02/end`、`ch01/end`、根目录测试和 `uv run mkdocs build --strict`。

## 不要做

- 不改 tokenizer、samples、`GPTConfig` 字段、第 1 章前向数值；
- 不把第 3 章 toy stack/stage 逻辑带进 `ch04/end`；
- 不引入 autograd、`torch.nn` 训练模块或优化器；
- 不提前写第 5 章优化器和第 6 章训练循环。
