# 第 3 章进度：3.1 完成

## 本节新增了什么

- `src/llm101/stage1.py`：两参数 next-token 预测器；`sigmoid`、两类概率/损失、平均交叉熵、解析梯度、固定步长训练和 JSONL 指标。
- `scripts/train_stage.py --stage 1`：从 `w=0`、`b=5` 训练 50 步，打印手调起点、若干中间步和终点，并写出 `artifacts/stages/metrics-stage-1.jsonl`。
- `scripts/render_stage_figures.py --stage 1`：读取 metrics，生成 `docs/assets/ch03/architecture-3.1.svg` 和 `loss-3.1.svg`。
- `docs/course/ch03/3.1.md`：问题 → 手调 A 成功 → 同一套参数 B 失败 → 交叉熵/平均损失 → 50 步训练 → 训练是什么/产出物/全流程 → toy stack/训练链。
- `tests/test_stage_training.py`：手算损失、梯度有限差分、训练折中、指标写入。

第 2 章的 tokenizer、`samples/`、模型和层保持不变；3.1 的两参数模型是示意，不进入后续共享基线。3.2–3.8 仍待写；`Parameter`、各层 `backward`、稳定 CE 和 toy stack 训练还没有实现。

## 怎么验证

```bash
cd ch03/end
uv sync --extra dev
uv run python scripts/train_stage.py --stage 1
uv run python scripts/render_stage_figures.py --stage 1
uv run pytest -q
```

预期：

- stage 1 的起点：`w=0`、`b=5`，`L_A=0.006715`、`L_B=5.006715`、平均 `2.506715`。
- 50 步后：`w=-2.581152`、`b=3.849936`，`L_A=0.247776`、`L_B=0.238373`、平均 `0.243074`。
- 这是折中：A 的 loss 从 `0.0067` 略升到 `0.2478`，B 从 `5.0067` 大幅降到 `0.2384`，平均从 `2.5067` 降到 `0.2431`。理想解 `w=-10,b=15` 时 A/B 都约 `0.0067`，但 50 步固定步长训练没有走到那里。
- `tests/test_stage_training.py` 通过；`ch03/end` 当前 64 passed。
- 图在 1400/700/390 审核通过后才算完成；引用处的 `?v=N` 同步更新。

## 下一节入口

3.2 会先正式定义导数、梯度、链式法则和有限差分，再用 toy stack 的输出层训练 200 步，产生后续 3.3–3.8 共用的 `stage2`。3.1 的两参数模型只解释“为什么需要训练”，不承接权重。
