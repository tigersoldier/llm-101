# 第 3 章进度：3.1–3.2 完成（3.1 只评估）

## 本节新增了什么

- 3.1：`src/llm101/loss_report.py` 的固定权重评估（seed 7、seed 1、均匀预测）；`scripts/loss_report.py` 的三行输出；`docs/course/ch03/3.1.md`；一张函数曲线和两张评估图。
- 3.2：`src/llm101/stage2.py` 的 toy stack（`Embedding(512,16) → Linear(16,32) → Linear(32,512)`）；只训练输出层，保存共享的 `stage2.pt`。
- `scripts/show_gradients.py --stage 2`：输出层单个偏置的试探、导数/偏导数/梯度、标量链式法则、中心差分步长表和小 `Linear` 的手算/数值对照。
- `scripts/train_stage.py --stage 2`：7 对 next-token、200 步、固定步长 0.1；保存 `artifacts/stages/stage2.pt` 和 `metrics-stage-2.jsonl`。
- `scripts/render_stage_figures.py --stage 2`：生成 `architecture-3.2`、`loss-3.2`，以及 `03-scalar-model`、`02-derivative`、`02-partial-x`、`02-partial-y`、`03-tensor-matmul`、`03-tensor-embedding`、`02-gradient-slope`、`03-chain-rule`、`04-autograd-graph`。
- 测试：`tests/test_loss_report.py` 的 3.1 三个 loss、均匀基线和报告顺序；`tests/test_manual_gradients.py` 的有限差分检查；`tests/test_stage_training.py` 的 stage2 初始 loss、冻结层、checkpoint 往返、metrics、单参数试探和 200 步最终 loss 测试。

第 2 章的 tokenizer、`samples/`、模型结构保持不变；3.2 的 Embedding 和隐藏 Linear 冻结，只有输出层训练。3.3–3.8 仍待写；`Parameter`、各层通用 `backward`、稳定 CE 和后续 stage 训练还没有实现。

## 怎么验证

```bash
cd ch03/end
uv sync --extra dev
uv run python scripts/loss_report.py
uv run python scripts/show_gradients.py --stage 2
uv run python scripts/train_stage.py --stage 2
uv run python scripts/render_stage_figures.py --stage 1
uv run python scripts/render_stage_figures.py --stage 2
uv run pytest -q
```

预期：

- 3.1：seed 7 `6.247080`、seed 1 `6.226605`、均匀 `6.238325`；三组都在 `6.24` 附近，3.1 不训练。
- 3.2 手算：`f'(1)=8`，偏导数 `12/5`，梯度 `[2,12]`；小 `Linear` 的 `dW[0,1]=0.17`、`db=[0.5,0.1,0.4]`、`dX[0,0]=0.2`。
- 中心差分：`h=1e-2/1e-6/1e-9` 的误差约 `1e-4/1e-11/1e-8`；小 `Linear` 的最大相对误差约 `1e-10`。
- stage 2：总参数 `25,632`、可训练 `16,896`、冻结 `8,736`；200 步 loss `6.238472→3.250809`；`stage2.pt` reload match 为 `True`。
- `ch03/end` 当前 73 passed；`ch03/start` 仍是 59 passed / 3 failed（预期 `TODO 3.3/3.4/3.7`）。
- 图在 1400/700/390 审核通过后才算完成；引用处的 `?v=N` 同步更新。

## 下一节入口

3.3 会把梯度放进 `Parameter`（`value`、`grad`、`zero_grad`、`numel`），从 `stage2` 加载同一组输出层权重并验证 `Parameter` 迁移不改变数值。3.4 再实现通用 `Linear`/`Embedding.backward`，开始解冻隐藏层和 Embedding。
