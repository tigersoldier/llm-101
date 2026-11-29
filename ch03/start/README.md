# 第 3 章脚手架：从 loss 到梯度

这一章要回答的问题是：模型里的参数怎样从“随机数字”变成“能预测下一个 token 的数字”。3.1 先用第 2 章的随机权重、另一组随机权重和均匀预测对比平均 loss，把“学习 = 降低 loss”定义清楚；3.1 不训练、不引入导数；只在结尾把方向交给 3.2。之后才进入 `Parameter`、`Linear`/`Embedding`/`LayerNorm`/`GELU` 的反向传播、稳定交叉熵和逐节 stage 训练。

这个目录是起点脚手架：它保留了第 2 章冻结的 tokenizer、教学语料、模型和层，新增了本章的空壳、三个红测试和 stage 训练入口。它不要求现在就能训练 toy stack；`end/` 会随 3.1–3.8 逐节完成。

## 先跑哪个失败测试

```bash
cd ch03/start
uv sync --extra dev
uv run pytest -q
```

预期看到 3 个失败，失败信息分别指向：

- `TODO 3.3`：`Parameter` 还没有保存 `value`/`grad`；
- `TODO 3.4`：`Linear`/`Embedding` 的 `backward` 还是空壳；
- `TODO 3.7`：稳定 softmax 交叉熵还是空壳。

第一个测试在 3.3 转绿，第二个在 3.4 转绿，第三个在 3.7 转绿；完整验收在 3.8。3.1 本身只建立 loss 目标和三组评估，不训练，也不要求这三个测试转绿。

## 按什么顺序读代码

1. `src/llm101/parameters.py`：`Parameter` 空壳；
2. `src/llm101/layers.py`：`Linear`/`Embedding`/`LayerNorm`/`GELU` 的前向与 `backward` 空壳；
3. `src/llm101/losses.py`：`softmax_cross_entropy` 空壳；
4. `src/llm101/gradcheck.py`：已经提供的中心差分工具；
5. `tests/test_manual_gradients.py`：三个红测试；
6. `scripts/train_stage.py`、`scripts/render_stage_figures.py`：stage 训练/画图入口的空壳；
7. `src/llm101/model.py`：之后会随 `Parameter` 迁移改动的 `parameters()` 和 `.value`。

`baseline.py`、`tokenizer.py`、`samples/` 和第 2 章测试保留下来，供回归对照；第 2 章的 tokenizer 演示脚本和报告测试已经删除，以 `ch02/end/` 为准。
