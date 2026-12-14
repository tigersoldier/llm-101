# 第 3 章进度：3.1–3.8 完成（3.1 只评估）

## 本节新增了什么

- 3.1：`src/llm101/loss_report.py` 的固定权重评估（seed 7、seed 1、均匀预测）；`scripts/loss_report.py` 的三行输出；`docs/course/ch03/3.1.md`；一张函数曲线和两张评估图。
- 3.2：`src/llm101/stage2.py` 的 toy stack（`Embedding(512,16) → Linear(16,32) → Linear(32,512)`）；只训练输出层，保存共享的 `stage2.pt`。
- 3.3：`src/llm101/parameters.py` 的 `Parameter`（`value`/`grad`/`zero_grad`/`numel`）；`layers.py`、`model.py` 的字段与 `.value` 迁移；`scripts/show_gradients.py --stage 3` 的生命周期、前向等价和参数量；从 `stage2` 继续训练输出层 200 步，保存 `stage3.pt`。
- 3.4：`Linear.backward`、`Embedding.backward`、前向缓存与形状校验；从 `stage2` 训练全部 25,632 个参数 200 步，保存 `stage4.pt`。
- 3.5：`LayerNorm.backward` 的均值/方差修正；从 `stage2` 插入 `LayerNorm(16)`，训练 25,664 个参数 200 步，保存 `stage5.pt`。
- 3.6：精确 `erf` GELU 与反向；从 `stage2` 插入 LN+GELU，训练 25,664 个参数 200 步，保存 `stage6.pt`。
- 3.7：`softmax_cross_entropy` 的稳定实现、next-token shift、逐位置 loss/PPL；从 `stage2` 用稳定 CE 训练 `stage7.pt`。
- 3.8：全章梯度检查、常见错误、从 `stage2` 最终训练 400 步保存 `stage8.pt`，并完成第 4 章交接。
- `scripts/train_stage.py --stage 2`：7 对 next-token、200 步、固定步长 0.1；保存 `stage2.pt` 和 `metrics-stage-2.jsonl`。
- `scripts/train_stage.py --stage 3`：读取 `stage2.pt`，用 `Parameter` 包装同一组参数再训练 200 步；保存 `stage3.pt` 和 `metrics-stage-3.jsonl`。
- `scripts/train_stage.py --stage 4`：读取 `stage2.pt`，训练 Embedding、隐藏 Linear 和输出 Linear 全部 25,632 个参数 200 步；保存 `stage4.pt` 和 `metrics-stage-4.jsonl`。
- `scripts/train_stage.py --stage 5`：读取 `stage2.pt`，插入 LayerNorm 后训练全部 25,664 个参数 200 步；保存 `stage5.pt` 和 `metrics-stage-5.jsonl`。
- `scripts/train_stage.py --stage 6`：读取 `stage2.pt`，插入 LN 和 GELU 后训练全部参数 200 步；保存 `stage6.pt` 和 `metrics-stage-6.jsonl`。
- `scripts/train_stage.py --stage 7`：读取 `stage2.pt`，使用稳定 softmax 交叉熵训练全部参数 200 步；保存 `stage7.pt` 和 `metrics-stage-7.jsonl`。
- `scripts/train_stage.py --stage 8`：同一稳定 CE 架构训练 400 步；保存 `stage8.pt` 和 `metrics-stage-8.jsonl`。
- `scripts/render_stage_figures.py --stage 2`：生成 `architecture-3.2`、`loss-3.2`，以及 3.2 的机制图。
- `scripts/render_stage_figures.py --stage 3`：生成 `architecture-3.3`、`loss-3.3` 和 `05-parameter`。
- `scripts/render_stage_figures.py --stage 4`：生成 `architecture-3.4`、`loss-3.4`、`06-linear-backward` 和 `07-embedding-scatter`。
- `scripts/render_stage_figures.py --stage 5`：生成 `architecture-3.5`、`loss-3.5` 和 `08-layernorm-backward`。
- `scripts/render_stage_figures.py --stage 6`：生成 `architecture-3.6`、`loss-3.6`、`12-gelu-phi-erf`、`09-gelu-tanh`、`10-gelu-exact` 和 `11-gelu-derivative`。
- `scripts/render_stage_figures.py --stage 7`：生成 `architecture-3.7`、`loss-3.7`、`13-next-token` 和 `14-loss-gradient`。
- 测试：3.1 的三个 loss、均匀基线和报告顺序；3.2 的有限差分检查；3.3 的 `Parameter` 生命周期、层迁移、stage3 起点/保存，以及 `Parameter` 版本与裸张量对照的逐步 loss 一致性；3.4 的 Linear/Embedding 解析梯度、展平、重复 id 散射和 stage4 全参数训练；3.5 的 LayerNorm 修正项、朴素公式失败、常量输入和 stage5 插入/保存；3.6 的精确 GELU、tanh 差异、导数和 stage6 插入/保存；3.7 的 softmax、稳定 CE、梯度、shift、PPL 和 stage7 插入/保存；3.8 的整链抽样梯度检查、stage8 插入/保存和 400 步运行。

第 2 章的 tokenizer、`samples/`、模型结构保持不变；3.2/3.3 的 Embedding 和隐藏 Linear 冻结，只有输出层训练；3.4 起全部参数可训练；3.5 插入 LayerNorm；3.6 再插入 GELU；3.7 换成稳定 softmax 交叉熵；3.8 完成 400 步最终训练和整链检查。

## 怎么验证

```bash
cd ch03/end
uv sync --extra dev
uv run python scripts/loss_report.py
uv run python scripts/show_gradients.py --stage 2
uv run python scripts/show_gradients.py --stage 3
uv run python scripts/show_gradients.py --stage 4
uv run python scripts/show_gradients.py --stage 5
uv run python scripts/show_gradients.py --stage 6
uv run python scripts/show_gradients.py --stage 7
uv run python scripts/show_gradients.py --stage 8
uv run python scripts/train_stage.py --stage 2
uv run python scripts/train_stage.py --stage 3
uv run python scripts/train_stage.py --stage 4
uv run python scripts/train_stage.py --stage 5
uv run python scripts/train_stage.py --stage 6
uv run python scripts/train_stage.py --stage 7
uv run python scripts/train_stage.py --stage 8
uv run python scripts/render_stage_figures.py --stage 1
uv run python scripts/render_stage_figures.py --stage 2
uv run python scripts/render_stage_figures.py --stage 3
uv run python scripts/render_stage_figures.py --stage 4
uv run python scripts/render_stage_figures.py --stage 5
uv run python scripts/render_stage_figures.py --stage 6
uv run python scripts/render_stage_figures.py --stage 7
uv run python scripts/render_stage_figures.py --stage 8
uv run pytest -q
```

预期：

- 3.1：seed 7 `6.247080`、seed 1 `6.226605`、均匀 `6.238325`；三组都在 `6.24` 附近，3.1 不训练。
- 3.2 手算：`f'(1)=8`，偏导数 `12/5`，梯度 `[2,12]`；小 `Linear` 的 `dW[0,1]=0.17`、`db=[0.5,0.1,0.4]`、`dX[0,0]=0.2`。
- 中心差分：`h=1e-2/1e-6/1e-9` 的误差约 `1e-4/1e-11/1e-8`；小 `Linear` 的最大相对误差约 `1e-10`。
- stage 2：总参数 `25,632`、可训练 `16,896`、冻结 `8,736`；200 步 loss `6.238472→3.250809`；`stage2.pt` reload match 为 `True`。
- stage 3：从 `stage2` 的 `3.250809` 开始，200 步降到 `2.236750`；三个层的前向最大绝对差都是 `0.000e+00`；`stage3.pt` reload match 为 `True`。
- stage 4：从 `3.250809` 训练全部参数 200 步到 `1.857451`；`dW[0,1]=0.17`、`db[1]=0.10`、`dX[0,0]=0.20`；重复 id 的行 `[6,8]`，其余行零；`stage4.pt` reload match 为 `True`。
- stage 5：从 `3.246594` 训练全部 25,664 个参数 200 步到 `0.003913`；`LayerNorm` 的反向检查与 stage4 的 `dX`/`dW`/`db` 检查都通过；`stage5.pt` reload match 为 `True`。
- stage 6：从 `3.248696` 训练全部 25,664 个参数 200 步到 `0.007758`；精确 GELU 与 tanh 的固定点最大差 `4.123e-04`；`stage6.pt` reload match 为 `True`。
- stage 7：稳定 CE 从 `3.248696` 训练全部参数 200 步到 `0.007757`；英文平均 loss/PPL `1.930223/6.891047`，中文 `2.419786/11.243458`；`stage7.pt` reload match 为 `True`。
- stage 8：从 `stage2` 训练 400 步到 `0.002399`；前 200 步与 stage 7 相同；`stage8.pt` reload match 为 `True`。
- `ch03/end` 当前 113 passed；`ch03/start` 仍是 59 passed / 3 failed（预期 `TODO 3.3/3.4/3.7`）。
- 图在 1400/700/390 审核通过后才算完成；引用处的 `?v=N` 同步更新。

## 下一章入口

第 3 章结束。第 4 章从这里继续：在现有 `Parameter`、四个层反向、稳定 CE 和 `gradcheck.py` 之上补注意力、block、整模型反向和绑定输出梯度。
