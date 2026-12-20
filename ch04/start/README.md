# 第 4 章脚手架：从层反向到整模型反向

第 3 章结束时，`Parameter`、`Linear`/`Embedding`/`LayerNorm`/`GELU` 的反向、稳定 softmax 交叉熵和 `gradcheck.py` 已经完成；`TinyGPT` 仍然只有前向计算。第 4 章要补上真实模型的注意力反向、Pre-LN block 反向、整模型反向和绑定输出头梯度，并用有限差分与因果性测试验收。本章不训练，不引入优化器、训练循环、真实语料或损失曲线。

这个目录是起点脚手架：它保留了第 3 章冻结的 tokenizer、教学语料、模型、层、`Parameter`、稳定交叉熵和有限差分工具，删除了第 3 章 toy stack 和 stage 训练内容；`attention.py`、`model.py` 加入了反向空壳，并新增 3 个红测试。`end/` 会随 4.1–4.6 逐节完成。

## 先跑哪个失败测试

```bash
cd ch04/start
uv sync --extra dev
uv run pytest -q
```

预期看到 3 个失败，失败信息分别指向：

- `TODO 4.1/4.2`：`softmax_backward` 与 `attention_context_backward` 还是空壳，测试是 `test_attention_context_backward_matches_finite_differences`；
- `TODO 4.4`：`TransformerBlock.backward` 还是空壳，测试是 `test_block_backward_returns_input_gradients`；
- `TODO 4.5`：`TinyGPT.backward` 还是空壳，测试是 `test_model_backward_records_tied_embedding_gradient`。

第一个测试在 4.1 实现 helper 后转绿，第二个在 4.4 转绿，第三个在 4.5 转绿；完整验收在 4.6。

## 按什么顺序读代码

1. `src/llm101/attention.py`：`MultiHeadSelfAttention.forward`，以及 `softmax_backward`、`attention_context_backward`、`MultiHeadSelfAttention.backward` 的空壳；
2. `src/llm101/model.py`：`TransformerBlock.forward`/`backward` 与 `TinyGPT.forward`/`forward_with_cache`/`backward` 的空壳；
3. `tests/test_attention_backward.py`、`tests/test_block_backward.py`、`tests/test_model_backward.py`：三个红测试；
4. `src/llm101/parameters.py`、`layers.py`、`losses.py`、`gradcheck.py`：第 3 章留下的已实现部分，本章复用；
5. `src/llm101/baseline.py`、`tokenizer.py`、`samples/` 和第 1–2 章测试保留下来，供回归对照。

## 不要做

- 不改 tokenizer、`samples/`、`GPTConfig` 字段、第 1 章前向数值；
- 不把第 3 章的 `stage2.py`、stage 脚本、`next_token.py`、`loss_report.py` 或 toy-stack 测试带回本章；
- 不引入 autograd、`torch.nn` 训练模块或优化器；
- 不提前写第 5 章优化器和第 6 章训练循环。
