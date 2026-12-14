# 第 3 章 参数、层与手写梯度

第 2 章结束时，tokenizer 已经冻结：一份约 512 个 token 的联合词表、`encode`/`decode`/`vocab_size`/`bos_id`/`eos_id` 五个接口，以及英中两句固定样例。模型仍然只有前向计算，权重是 seed 7 的随机初始化，`the cat sat on the mat` 输出的 512 个分数没有语义。

第 3 章从“学习到底指什么”开始。3.1 先用第 2 章的随机权重在一个 7 对 next-token 小数据集上算出平均 loss，再和另一组随机权重、均匀预测对照：三组都停在随机猜测附近。由此把学习定义成“用数据调整参数，使训练集上的平均 loss 变小”；这一节只定义目标、不训练，也不引入导数；最后只把“怎样找方向”交给 3.2。3.2 才从“怎样找方向”引入导数、梯度和链式法则，并产生共享的 `stage2` 基线。

全书不使用 PyTorch 的自动求导（autograd）；这一章手写有代表性的梯度，是为了让链式法则、形状和归约维在代码里显形。第 4 章再把注意力、block 和整模型的反向补齐。

整体规划见仓库根目录 `PLAN.md` 的 §5 与 §16–17，全书写作风格见 `STYLE.md`；本章小节计划在 `sections/`。

## 目录

```text
ch03/
├── README.md          # 本文件：章节总览、训练链、小节清单、写作流程
├── sections/          # 8 个小节的计划：目标、内容安排、涉及代码、验收
├── start/             # 已建：ch02/end 的副本 + Parameter/backward/losses 空壳 + 3 个红测试
└── end/               # 3.1–3.8 完成；含 stage 2–8 训练与图
```

## 小节清单

|小节|标题|一句话目标|
|---|---|---|
|3.1|学习与 loss：怎样判断模型变好了|用第 2 章随机权重、另一组随机权重和均匀预测对比 7 对上的平均 loss；从“概率越低惩罚越大、取对数防下溢、取平均可比”引入 $-\log p$；只定义目标，不训练|
|3.2|梯度、链式法则与有限差分|先从输出层单个偏置的试探找方向，再引入导数/偏导数/梯度、链式法则、中心差分与 float64；从初始权重训练输出 Linear 200 步，保存 `stage2`|
|3.3|Parameter：值、梯度与清零|`value`/`grad`/`zero_grad`/`numel`；梯度累加与清零；从 `stage2` 包装同一组参数继续训练 200 步，并证明与裸张量对照一致|
|3.4|Linear 与 Embedding：梯度怎样累加到参数|`dX`/`dW`/`db`；批次展平；重复 token 的 `index_add_`；从 `stage2` 开始训练 Embedding + 两个 Linear，保存 `stage4`|
|3.5|LayerNorm 的反向|均值/方差耦合、两个修正项、`dgain`/`dbias`；从 `stage2` 插入 LayerNorm 并训练 200 步，保存 `stage5`|
|3.6|GELU：从 tanh 近似到精确式|精确 `erf` 形式与导数；与第 1 章 tanh 近似的输出差异；从 `stage2` 插入 LayerNorm+GELU 并训练 200 步，保存 `stage6`|
|3.7|Softmax 交叉熵与 next-token 目标|稳定 softmax、交叉熵、`(p - onehot) / N_t`、shift、逐位置 loss、平均 loss 与 PPL；从 `stage2` 换成稳定 CE 并训练 200 步，保存 `stage7`|
|3.8|梯度检查、全章验收与交接|统一有限差分检查、常见错误、从 `stage2` 最终训练 400 步、全量测试与第 4 章交接|

小节页面随写作进度上线；标题是路线图，正文在各自小节展开。

## 主线：从 loss 到梯度，再到逐节训练链

- 英文：`the cat sat on the mat`，ids `[1,366,185,186,21,2]`。
- 中文：`小猫坐在垫子上`，ids `[1,365,184,207,2]`。
- 真实模型配置：`GPTConfig(vocab_size=512, d_model=16, n_layers=2, n_heads=2, d_ff=32, max_seq_len=16)`，seed 7，12,928 参数；旧词表 68 用于 5,824 和回归。

### 3.1：学习 = 降低 loss

第 2 章的模型能完成前向计算，但权重是 seed 7 的随机初始化；它没有从数据里学到任何东西。要把“学习”说清楚，先要有一个能比较的数字。3.1 缩小任务：只看 7 对非冲突 next-token（`366→185`、`185→186`、`186→21`、`21→2`、`365→184`、`184→207`、`207→2`），模型在每个位置输出 512 个概率，只读正确目标的概率 $p$。

单对用 $-\log p$ 衡量“坏程度”：$p=0.99$ 时 `0.010`，$p=0.5$ 时 `0.693`，$p=0.01$ 时 `4.605`，$p=10^{-6}$ 时 `13.816`。取负号让概率高时 loss 小；取对数把多个样例的概率乘积变成求和，避免下溢；除以 $N_t=7$ 得到平均 loss，让不同大小的数据集可以比较。一个标量才能给参数设置全序；多个分开的 loss 会互相冲突，无法决定往哪边走。loss 定义成“坏的程度”，所以越小越好；如果定义成正确概率，则越大越好，只差一个负号。

实际评估（不训练）：

|参数设置|平均 loss|
|---|---:|
|第 2 章固定权重（seed 7）|`6.247080`|
|另一组随机权重（seed 1）|`6.226605`|
|均匀预测（参照，$\log 512$）|`6.238325`|

三组都在 `6.24` 附近，差别约 `0.02`；换随机种子只是碰运气，不是学习。3.1 由此给出工作定义：学习是使用数据调整参数，使训练数据上的平均 loss 变小；它不规定方法，也不展示更新。图 3.1-1 画 $-\log p$ 的函数曲线，图 3.1-2 对比这三组 loss，图 3.1-3 画“数据 → TinyGPT → softmax → 目标概率 → 平均 loss”的评估流程，明确标注“不更新参数”。下一节才问：模型有上万个参数，怎样找到让 loss 更小的方向？

### toy stack 与逐节训练链

3.1 只评估第 2 章的 `TinyGPT`；3.2 起换成 toy stack：

```text
Embedding(512,16) → [LayerNorm(16)] → Linear(16,32) → [GELU] → Linear(32,512)
```

3.2–3.4 没有 LayerNorm/GELU；3.5 在 Embedding 和第一个 Linear 之间插入 LayerNorm；3.6 在两个 Linear 之间插入 GELU。输出层始终是 `Linear(32,512)`，所以权重可以逐节继承。它是教学用工作台，不是 `TinyGPT`，没有注意力、残差和绑定输出；第 4 章换成真实模型反向。

**训练链**：3.3–3.8 都从 3.2 结尾的 `stage2` 权重开始，不逐节累积；3.2 从初始权重训练并产生 `stage2`。3.1 只做评估，不产生 checkpoint，也不进入这条链。

|节|起始权重|本节架构变化|可训练参数|步数|保存|图|
|---|---|---|---|---|---|---|
|3.1|第 2 章初始权重|`TinyGPT`（12,928 参数）|不训练|0|—|`loss-curve-3.1`、`loss-3.1`、`architecture-3.1`（评估）|
|3.2|初始 toy stack|`Embedding → Linear(16,32) → Linear(32,512)`|只训练输出 Linear；E/W1 冻结|200|`stage2`|`architecture-3.2`、`loss-3.2`|
|3.3|`stage2`|同上|只训练输出 Linear；`Parameter` 包装|200|`stage3`|`architecture-3.3`、`loss-3.3`；loss `3.251→2.237`|
|3.4|`stage2`|同上|Embedding + 两个 Linear 全部可训练|200|`stage4`|`architecture-3.4`、`loss-3.4`；loss `3.251→1.857`|
|3.5|`stage2`|插入 `LayerNorm(16)`|Embedding + LN + 两个 Linear|200|`stage5`|`architecture-3.5`、`loss-3.5`；loss `3.247→0.004`|
|3.6|`stage2`|插入 `GELU`|同 3.5；GELU 无参数|200|`stage6`|`architecture-3.6`、`loss-3.6`；loss `3.249→0.008`|
|3.7|`stage2`|同 3.6；稳定 CE/next-token|全部可训练|200|`stage7`|`architecture-3.7`、`loss-3.7`；loss `3.249→0.008`|
|3.8|`stage2`|同 3.7；最终训练|全部可训练|400|`stage8`|`architecture-3.8`、`loss-3.8`|

参数量：

- 3.2–3.4：Embedding 8,192 + 隐藏 Linear 544 + 输出 Linear 16,896 = 25,632；3.2/3.3 只训练输出层的 16,896，3.4 训练全部 25,632。
- 3.5 起：再加 LayerNorm 32，总计 25,664；全部可训练。GELU 没有参数。
- 3.1 评估的是第 2 章 `TinyGPT`（12,928 参数），不计入 toy stack。

**固定训练数据**：7 对非冲突 next-token：

`366→185`、`185→186`、`186→21`、`21→2`、`365→184`、`184→207`、`207→2`。

排除 `1→366` 与 `1→365`：toy stack 只看最后一个 token，两对同一个输入 `1` 却要不同目标，无法同时拟合；这正说明真实模型需要上下文/注意力（第 4 章）。

**训练协议**：全批量 7 对；平均交叉熵；固定步长 0.1；3.2 的循环把梯度留在局部变量，3.3 起累加到 `Parameter.grad` 并在每步 `zero_grad`；最小 SGD（`p.value -= lr * p.grad`）；3.2–3.7 各 200 步，3.8 400 步；固定 seed 7；若 0.1 的曲线发散，整体调小步长并在所有节保持一致。3.2–3.6 的 stage 训练用一个临时的、未做数值稳定优化的平均交叉熵（只用于小 logits）；3.7 换成 `losses.softmax_cross_entropy`，并用测试证明两者数值一致。优化器/训练循环的正式实现仍在第 5、6 章；这里的 SGD 是 stage 检查用的教学脚手架。

**为什么从 `stage2` 开始**：这样 3.3–3.8 的损失曲线都以同一组权重为起点，便于比较“本节新增的参数/结构带来了什么”，而不是把前面所有节的训练累积在一起。真正的续训在第 10 章。`train_stage.py` 当前实现 stage 2–8：`--stage 2` 产生 `stage2.pt`，stage 3–8 用 `--from-checkpoint` 读取 `stage2.pt`、用 `--checkpoint` 指定输出；stage 8 默认 400 步。

### 管线随小节增长

|节|本节新增/换上的步骤|节末示例输出|
|---|---|---|
|3.1|第 2 章随机权重评估；$-\log p$；平均 loss；标量目标|seed 7 `6.247080`、seed 1 `6.226605`、均匀 `6.238325`；`loss-curve-3.1`/`loss-3.1`/`architecture-3.1`|
|3.2|导数/链式法则/有限差分；toy stack 输出层训练|解析/数值对照；`stage2` 的 200 步 loss `6.238472→3.250809`；`architecture-3.2`/`loss-3.2`|
|3.3|`Parameter`；同架构再训练|`stage3` 从 `3.250809` 继续到 `2.236750`；20 步裸张量对照在 `1e-9` 内一致（测试用 3 步小 checkpoint，仅验证运算一致）；`architecture-3.3`/`loss-3.3`|
|3.4|通用 Linear/Embedding 反向；全部参数可训练|`stage4` 从 `3.250809` 到 `1.857451`；`architecture-3.4`/`loss-3.4`|
|3.5|插入 LayerNorm；两个修正项|`stage5` 从 `3.246594` 到 `0.003913`；`architecture-3.5`/`loss-3.5`/`08-layernorm-backward`|
|3.6|精确 GELU；tanh 对照|`stage6` 从 `3.248696` 到 `0.007758`；`architecture-3.6`/`loss-3.6`/`12-gelu-phi-erf`/`09-gelu-tanh`/`10-gelu-exact`/`11-gelu-derivative`|
|3.7|稳定 CE/next-token|`stage7` 从 `3.248696` 到 `0.007757`；与临时 CE 数值一致；`architecture-3.7`/`loss-3.7`/`13-next-token`/`14-loss-gradient`|
|3.8|最终训练与检查|`stage8` 从 `3.248696` 到 `0.002399`；整链抽样最大相对误差 `5.105e-06`；113 passed；`architecture-3.8`/`loss-3.8`/`16-gradient-check`|

3.1 先建立 loss 目标并测量随机权重；3.2 正式给导数/检查工具并训练 `stage2`；3.3 把梯度放进 `Parameter`；3.4–3.6 按层推反向并逐节插入结构；3.7 接上稳定损失；3.8 做检查、最终训练和交接。模型的前向计算（真实 `TinyGPT`）没有结构性变化，本章不重画 `architecture-N.svg`；本章的 `architecture-3.N` 是 stage 工作台图。

### 旧小节编号 → 新小节编号

本章在旧大纲的六个机制节之外增加起点节 3.1 和验收节 3.8，并把有限差分从最后移到所有层反向之前：

- 旧 3.1（`Parameter` 与手写反向）→ 新 3.2（梯度、链式法则与有限差分）+ 新 3.3（`Parameter`）；
- 旧 3.2（Linear 与 Embedding 的反向）→ 新 3.4；
- 旧 3.3（LayerNorm 的反向）→ 新 3.5；
- 旧 3.4（GELU：从 tanh 近似到精确式）→ 新 3.6；
- 旧 3.5（Softmax 交叉熵与 next-token 目标）→ 新 3.7；
- 旧 3.6（有限差分与梯度检查）→ 新 3.2（工具）+ 新 3.8（全章检查）。

旧大纲没有正文页面，只有 `docs/course/ch03/index.md` 的小节表；本次同步改写该页与 `PLAN.md` §5、§16–17，不涉及 `mkdocs.yml` 的子导航（小节页面尚未创建）。

## `start/` 与 `end/` 的清单

`ch03/start/` 从 `ch02/end/` 复制后：

- 删除第 2 章专用文件：`scripts/show_tokenizer.py`、`scripts/tokenizer_report.py`、`tests/test_show_tokenizer.py`、`tests/test_report.py`。第 2 章的 tokenizer 演示与报告仍以 `ch02/end/` 为准。
- 保留：`baseline.py`（`test_regression.py`/`test_linked_encode.py` 复用固定样例常量）、`tokenizer.py`、`samples/`、`model.py`、`layers.py`、`attention.py`、`tests/test_tokenizer.py`、`tests/test_linked_encode.py`、`tests/test_samples.py`、`tests/test_structure.py`、`tests/test_layers.py`、`tests/test_regression.py`、`tests/data/ch01-logits.json`。
- 新增：`losses.py` 的 `softmax_cross_entropy` 空壳；`gradcheck.py` 的完整 `finite_difference`/`relative_error`；`layers.py` 的 `backward` 空壳；`scripts/train_stage.py` 的 stage 2–8 空壳；`scripts/loss_report.py` 的空壳；`scripts/render_stage_figures.py` 的空壳；`tests/test_manual_gradients.py` 的 3 个红测试；`README.md`。
- `parameters.py` 已有 `Parameter` 空壳（第 1 章保留），把占位错误信息改成 `TODO 3.3`；本章补上 `value`/`grad`/`zero_grad`/`numel`。

`ch03/end/` 最终是本章完成态；3.1–3.8 已完成。下面的清单保留为本章实现范围：

- 实现 `parameters.py`、`layers.py` 的四个 `backward`、`losses.py` 的稳定 softmax 交叉熵；
- 把 `Linear`、`Embedding`、`LayerNorm` 的权重/增益/偏置包成 `Parameter`，`forward` 改用 `.value`；
- 把 `model.py` 的 `parameters()` 改为返回 `Parameter`；`attention.py` 不需要改；`model.py` 的 `forward` 只做 `.value` 适配；
- 新增 `scripts/loss_report.py`（3.1 评估）、`scripts/train_stage.py`（3.2–3.8 stage 训练）、`scripts/render_stage_figures.py`（architecture/loss 图）、`scripts/show_gradients.py`（机制输出）；
- 新增 `tests/test_parameters.py`、`tests/test_manual_gradients.py`、`tests/test_losses.py`、`tests/test_stage_training.py`；更新 `tests/test_layers.py` 与 `tests/test_regression.py`；
- 保持 `tokenizer.py`、`samples/`、`GPTConfig` 和模型前向计算结构不变（GELU 的精确化是唯一允许的数值变化）。

`ch02/end/` 保持冻结，本章不修改第 2 章的快照。

## 运行方式

```bash
cd ch03/end
uv run python scripts/loss_report.py              # 3.1：只评估，不训练
uv run python scripts/train_stage.py --stage 2   # 从初始权重训练，保存 stage2
uv run python scripts/train_stage.py --stage 3   # 从 stage2 开始
uv run python scripts/train_stage.py --stage 4
uv run python scripts/train_stage.py --stage 5
uv run python scripts/train_stage.py --stage 6
uv run python scripts/train_stage.py --stage 7
uv run python scripts/train_stage.py --stage 8
uv run python scripts/render_stage_figures.py --stage 1   # 3.1 函数曲线 + 评估图
uv run python scripts/render_stage_figures.py --stage 2
# … 3–8
uv run pytest -q
```

- `train_stage.py --stage N` 只使用第 N 节已有的组件；3.1 用 `loss_report.py`，不训练；3.2 从初始 toy stack 权重训练；3.3–3.8 将加载 `stage2`。
- stage 2 写 `metrics-stage-2.jsonl`/`stage2.pt`，stage 3 写 `metrics-stage-3.jsonl`/`stage3.pt`；`render_stage_figures.py --stage 1` 生成 3.1 的函数曲线和评估图，`--stage 2/3` 读取对应 metrics 生成 stage 图和机制图。
- 3.8 不新增 stage 7 之外的机制，复用 stage 7 的模型并延长到 400 步。
- 每节正文末尾贴 stage N 的实际输出（loss 曲线起点/终点、最终权重或参数计数）；数字一律来自实际运行。
- `scripts/show_gradients.py --stage 2/3` 已实现；它不负责训练，只打印解析/数值对照、步长表、`Parameter` 生命周期、前向等价和参数量。后续机制节按需扩展。

## 图与架构

- 图放在 `docs/assets/ch03/`，文件名用“语义名”。
- **每节两张图**：3.2–3.8 是 `architecture-3.N.svg`（训练了哪些参数、冻结/可训练、参数量）和 `loss-3.N.svg`（训练一定步数后的损失曲线）；3.1 例外，有三张：`loss-curve-3.1`（函数曲线）、`loss-3.1`（三组对比）和 `architecture-3.1`（评估流程）。
- **机制图按需**：3.2 `03-scalar-model`/`02-derivative`/`02-partial-x`/`02-partial-y`/`03-tensor-matmul`/`03-tensor-embedding`/`02-gradient-slope`/`03-chain-rule`/`04-autograd-graph`；3.3 `05-parameter`；3.4 `06-linear-backward`/`07-embedding-scatter`；3.5 `08-layernorm-backward`；3.6 `12-gelu-phi-erf`/`09-gelu-tanh`/`10-gelu-exact`/`11-gelu-derivative`；3.7 `13-next-token`/`14-loss-gradient`；3.8 `16-gradient-check`。共 20 张。总计约 37 张，写作时按需删减，但每节的两张 stage 图不能省。
- `loss-curve-3.1` 是 $-\log p$ 的函数曲线，不是训练曲线；`architecture-3.1` 是评估流程图；3.2 起 `architecture-3.N` 是 toy stack 的 stage 图，不是 `TinyGPT` 总架构。图注写清“只看最后一个 token”“不是 `TinyGPT`”。真实模型结构仍见第 1 章。
- `loss-3.1` 不是训练曲线，而是三组固定参数的平均 loss 对比；3.2 起 `loss-3.N` 的 x 轴是训练步数，y 轴是平均交叉熵，标出第 0 步、训练终点、起始 checkpoint（3.3–3.8 为 `stage2`）、步数和可训练参数。3.5/3.6 插入新结构后第 0 步可能跳变，要标出。
- 新增或修改 SVG 后，按 `docs/figures.md` 和 `llm101-figure-review` 在 1400/700/390 审核；没通过不算完成。

## 写作流程

每节按同一节奏进行：

1. 读 `sections/<编号>.md` 的“目标 / 内容安排 / 验收”。
2. 正文写到 `docs/course/ch03/<编号>.md`；页面上线时同步更新 `mkdocs.yml` 的子导航和 `docs/course/ch03/index.md` 的小节链接。
3. 代码在 `ch03/end/` 里实现。**3.1 时先把 `ch02/end/` 复制成 `ch03/start/`**，按上面的清单删除第 2 章专用文件、补空壳和三个红测试；之后只改 `end/`，`start/` 保持脚手架原样。
4. 跑该节“验收”里列出的测试或命令，包括 `train_stage.py --stage N`；新增测试放 `ch03/end/tests/`。
5. 全节写完先做一次指针自检：`grep -nE "第 [0-9]+ (章|节)|[0-9]+\.[0-9]+ " docs/course/ch03/*.md ch03/README.md`，确认没有指向已取消或已改号的章节或小节；插入/重编号按 `STYLE.md` §10 的传播清单处理。
6. 把 `sections/<编号>.md` 的“状态：待写”改成“状态：完成”，并在本文件的进度清单里打勾。
7. 正文和图分别交给独立 subagent 审核，按 `STYLE.md` §11 循环到双 PASS；不要用作者总结代替 reviewer 看实际文件。
8. 全章写完后，`ch03/end/` 即为第 4 章 `start/` 的来源。

**术语顺序**：3.1 从“概率越低惩罚越大、取对数防下溢、取平均可比”引入 $-\log p$、交叉熵/平均损失和学习的工作定义；不引入、不使用导数、梯度或更新；只在结尾把方向交给 3.2。3.2 正式定义导数、梯度、链式法则和有限差分；3.3 讲 `Parameter` 和梯度累加；3.4 讲 `dX`/`dW`/`db` 和上游梯度；3.7 定义稳定 softmax 交叉熵、next-token 和 PPL。`Parameter` 类、层 `backward`、交叉熵的正式实现仍按 3.3/3.4–3.6/3.7 的顺序出现。

**不用 autograd**：本章所有梯度都是手写解析式；`Parameter.value` 不能带 `requires_grad`。扩展阅读会解释自动微分和生产实践，但正文实现不使用它。

**数值毕业**：GELU 从第 1 章的 tanh 近似换成精确 `erf` 形式，是 `PLAN.md` 允许的两处数值“毕业”之一。其余前向计算数值不变；要附 GELU 输出差异测试、非 GELU 层的前向计算等价测试，以及旧 logits 回归的容差说明。

**类型注解**：正文和示例里的 Python 代码必须带完整参数与返回注解（含 `-> None`），示例与真实代码一致；`tests/test_docs_examples.py` 检查 `docs/**/*.md` 的 Python 代码块。

**函数结构**：每节按概念小节组织。最终算法相关的函数（`Parameter`、各层 `backward`、`softmax_cross_entropy`）在自己的概念小节里给用法、输入输出、输入输出样例和带注释的签名，再给参考实现，最后给实际结果。`finite_difference`、`train_stage.py` 是测试/教学脚手架，直接给完整代码和用法；不要求读者先写空壳。复杂实现按 `STYLE.md` 先写编号步骤、最小例子和中间结果，再配矩阵或多阶段图。

### `start/README.md` 与 `end/README.md` 的固定段落

`ch03/start/README.md`：

1. 本章要做什么：3.1 用第 2 章随机权重和均匀预测对比平均 loss，定义“学习 = 降低 loss”，不训练；3.2 引入导数/梯度并训练输出层产生 `stage2`；3.3–3.8 从 `stage2` 训练。给权重加 `Parameter` 和梯度，补 `Linear`/`Embedding`/`LayerNorm`/`GELU` 的 `backward`，加稳定 CE 和 next-token；3.1 画函数曲线和评估图，3.2 起每节画 architecture/loss 图。
2. 先跑哪个失败测试：`cd ch03/start && uv sync --extra dev && uv run pytest -q`，应看到 3 个失败，失败信息指向 `TODO 3.3`、`TODO 3.4`、`TODO 3.7`；第一个测试在 3.3 转绿，第二个在 3.4 转绿，第三个在 3.7 转绿，完整验收在 3.8。
3. 按什么顺序读代码：`parameters.py` 的空壳 → `layers.py` 的 `forward`/`backward` 空壳 → `losses.py` 的空壳 → `gradcheck.py` 的工具 → `tests/test_manual_gradients.py` 的三个红测试；再看 `ch03/end/scripts/loss_report.py`、`scripts/train_stage.py` 的 stage 2–8 空壳和 `model.py` 里会随 `Parameter` 迁移改动的 `.value`。

`ch03/end/README.md`：

1. 本章新增了什么：3.1 的 `loss_report.py`、函数曲线与评估图；`Parameter`、四个层的 `backward`、稳定 softmax 交叉熵、next-token、`gradcheck.py`、`scripts/train_stage.py`、`scripts/render_stage_figures.py`、GELU 精确化与回归容差、3.2 起的 architecture/loss 图。
2. 怎么验证：`cd ch03/end && uv sync --extra dev && uv run pytest -q`；`uv run python scripts/train_stage.py --stage 8`；`uv run python scripts/render_stage_figures.py --stage 8`；记录实际测试数、loss 曲线和输出。
3. 下一章入口：`ch03/end/` 是第 4 章 `start/` 的来源；第 4 章在 `attention.py`、`model.py` 加注意力/block/整模型 `backward`，并处理绑定输出头的梯度累加；优化器第 5 章、训练第 6 章。

## 术语与引入时机

每节写完把新术语补进 `docs/glossary.md`，把短变量补进 `docs/variables.md`。第 3 章的值单独成列或成节，不覆盖第 1、2 章的取值。表中的“首次定义/实现”指第一次给出定义、公式或可运行实现；3.1 只定义 loss 和学习，`Parameter` 类、`backward`、交叉熵的正式实现仍按 3.3/3.4–3.6/3.7 的顺序出现。

|术语/概念|首次定义/实现|处理|
|---|---|---|
|next-token、$-\log p$、交叉熵/平均损失、标量目标|3.1|3.1 用第 2 章随机权重和均匀预测给定义与实测；不训练、不引入导数；3.2 正式定义梯度/链式法则，3.3 讲 `Parameter`，3.7 定义稳定 CE，优化器第 5 章|
|学习、参数、损失、梯度、更新|3.1/3.2|3.1 只给“学习 = 降低平均 loss”的工作定义；梯度/更新在 3.2；不要提前讲 `backward`|
|tokenizer 训练 vs 模型训练|3.1|第 2 章是统计合并，没有参数/损失/梯度；本章才是参数优化；不要把两个“训练”混用|
|检查点、推理|第 10、9 章展开|3.1 不展开训练产出物；第 3 章后续只把 checkpoint 当作 stage 基线，细节留给第 10、9 章|
|stage、`stage2`、共享基线、stage 训练|3.2|3.1 不训练；3.2 产生 `stage2`；3.3–3.8 从 `stage2` 开始；图注写清起始权重/步数|
|导数、偏导数、梯度|3.2|3.2 给极限定义、偏导数和链式法则；3.1 完全不使用导数，只定义 loss|
|链式法则|3.2|标量复合与张量上游梯度两种写法；不透支各层公式|
|有限差分、中心差分、步长、相对误差|3.2|中心差分公式、`h` 的取舍、float64；明确它只是检查工具|
|自动微分、计算图、反向模式|3.2 扩展阅读|扩展阅读不算正文首次定义；正文若再提，必须重新给定义|
|`Parameter`、梯度累加、`zero_grad`、`numel`|3.3|第一次给 `value`/`grad` 的形状、生命周期和累加理由；不是 `torch.nn.Parameter`|
|`backward`、上游梯度、`dX`/`dY`/`dW`/`db`|3.4|先给形状，再给公式；`d` 前缀表示与对应量同形状的梯度|
|`index_add_`|3.4|第一次使用时说明“把每个位置的梯度加到对应行，重复 id 会累加”；给最小例子|
|`dgain`/`dbias`、均值/方差修正项|3.5|先展示朴素公式的失败，再给两个修正项；不引入 Jacobian 术语|
|精确 GELU、`erf`、CDF/PDF|3.6|`erf` 在 1.5 已出现；这里重新给全称，并给导数和手算值|
|softmax 交叉熵、log-sum-exp、数值稳定|3.7|softmax 在 1.6 已出现；这里复述定义，再给稳定实现和交叉熵|
|next-token 目标、逐位置 loss、平均 loss、PPL|3.7|先用固定 ids 展示 shift，再给公式；PPL 第一次给定义|
|梯度检查|3.2/3.8|3.2 给工具，3.8 给全章检查和常见错误|
|学习率|第 5 章|3.1 不训练；3.2 的 stage 训练用“步长”，第 5 章正式给学习率和优化器|
|优化器、训练循环|第 5、6 章|3.2 用一个“沿负梯度走一步”的最小例子；stage 训练用最小 SGD 脚手架，优化器/循环第 5、6 章|
|绑定输出、整模型反向|第 4 章|本章只提一句指针；toy stack 用独立输出层，不实现绑定梯度|
|`<pad>`|推迟|固定序列不补齐；到真正需要 padding 的章节再引入|

短变量：`L`（标量目标）、`dX`/`dY`/`dW`/`db`/`dγ`/`dβ`（梯度）、`h`（有限差分步长）、`N_t`（参与平均的目标位置数）、`P`（参数个数）、`p`（softmax 概率向量）。`T`、`B`、`C`、`V`、`d_ff` 沿用第 1、2 章；第 2 章的 `N` 是 tokenizer 符号总数，本章不重复使用。

## 本章不做什么

- 不实现注意力、block 或 `TinyGPT.backward`（第 4 章）；本章只到层和损失。
- 不在库代码里实现优化器或训练循环；第 5、6 章才做。`train_stage.py` 的最小 SGD 只是 stage 检查脚手架，不进入 `optim.py`/`training.py`。
- 不接 TinyStories、不换 8192 词表（第 7 章）；tokenizer 与 `samples/` 冻结。
- 不缩放模型、不换 `Linear` 初始化（第 8 章）；初始化保持 0.02。
- 不加入 `<pad>`，不实现 padding 或 padding mask；固定序列不补齐。
- 正文实现不使用 autograd、`torch.nn` 模块或 `torch.optim`；所有梯度手写。测试可以用 `torch.nn.functional` 作为参考实现。
- 不做 KV cache、推理或生成（第 9 章）。

## 进度

- [x] 3.1 学习与 loss：怎样判断模型变好了
- [x] 3.2 梯度、链式法则与有限差分
- [x] 3.3 Parameter：值、梯度与清零
- [x] 3.4 Linear 与 Embedding：梯度怎样累加到参数
- [x] 3.5 LayerNorm 的反向
- [x] 3.6 GELU：从 tanh 近似到精确式
- [x] 3.7 Softmax 交叉熵与 next-token 目标
- [x] 3.8 梯度检查、全章验收与交接

## 提交与发布

- 直接提交并推送到主分支，不再开 PR；一次提交只做一件事（一节正文、一组图、或一次规范更新）。
- 推送后确认 Tests 与 Pages 工作流跑完，再回报“可在线查看”并给出页面地址。
- 只改被点名的范围；用户点名改正文时，不改小节标题、不改小节顺序。
- 图和正文都改了时，先确认 SVG 的 `?v=N` 已更新，再检查页面是否拿到新图。

## 交接

`ch03/end/` 是第 4 章 `start/` 的来源。第 4 章沿用本章的 `Parameter`、`Linear`/`Embedding`/`LayerNorm`/`GELU` 反向、`losses.py`、tokenizer 和 `samples/`，在 `attention.py`、`model.py` 上补注意力、block 和整模型反向，并处理绑定输出头的梯度累加。第 5 章才加优化器，第 6 章才跑训练循环。本章的 toy stack 和 stage 训练只用于梯度/损失检查，不进入第 4 章的模型代码。
