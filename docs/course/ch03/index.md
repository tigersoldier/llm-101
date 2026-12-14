# 第 3 章 参数、层与手写梯度

第 2 章结束时，tokenizer 已经冻结：约 512 个 token 的联合词表、`encode`/`decode`/`vocab_size`/`bos_id`/`eos_id` 五个接口，以及英中两句固定样例。模型仍然只有前向计算，权重是 seed 7 的随机初始化，`the cat sat on the mat` 输出的 512 个分数没有语义。

第 3 章从“学习到底指什么”开始。3.1 用第 2 章的随机权重在一个 7 对 next-token 小数据集上算平均 loss，再和另一组随机权重、均匀预测对照：三组都停在随机猜测附近。由此把学习定义成“用数据调整参数，使训练集上的平均 loss 变小”；3.1 只定义目标、不训练，也不引入导数；最后只把“怎样找方向”交给 3.2。3.2 才从“怎样找方向”引入导数、梯度和链式法则，并产生共享的 `stage2` 基线。3.3 把权重和它的梯度放进 `Parameter`，证明迁移没有改变前向数值，并从 `stage2` 继续训练出 `stage3`。3.4 实现 `Linear` 和 `Embedding` 的反向，把参数梯度真正累加到 `Parameter.grad`，再从 `stage2` 训练出全部参数可训练的 `stage4`。3.5 处理 `LayerNorm` 的均值/方差耦合，给出两个修正项，并在 `stage2` 上插入 LayerNorm 训练 `stage5`。3.6 把 GELU 从 tanh 近似换成精确 `erf` 式，推导导数，并插入 LayerNorm+GELU 训练 `stage6`。3.7 把临时平均交叉熵换成数值稳定的 softmax 交叉熵，讲清 next-token 的 shift、逐位置 loss 和 PPL，并从 `stage2` 训练 `stage7`。3.8 用同一套有限差分工具做全章检查，汇总常见梯度错误、测试与参数量，从 `stage2` 最终训练 400 步产生 `stage8`，并把第 4 章入口交代清楚。

全书不使用 PyTorch 的自动求导（autograd）；这一章手写有代表性的梯度，是为了让链式法则、形状和归约维在代码里显形。第 4 章再把注意力、block 和整模型的反向补齐。

## 本章目标

- 从第 2 章的随机权重出发，用一个小数据集定义“变好”：$p$ 越低惩罚越大、取对数防下溢、取平均可比；得到平均 loss。
- 说清为什么训练目标必须是一个标量、为什么是“降低”而不是“提高”；用 seed 7、seed 1 和均匀预测的实测说明随机权重不是学习。
- 说清学习的工作定义：使用数据调整参数，使训练数据上的平均 loss 变小；3.1 不涉及更新方法，3.2 才引入导数/梯度。
- 用 `Parameter` 保存 `value`、`grad`，并提供 `zero_grad`、`numel`；把第 1、2 章的裸张量迁进来，前向计算数值不变。
- 用链式法则推导 `Linear`、`Embedding`、`LayerNorm`、`GELU` 的反向；知道每个梯度的形状和归约维。
- 用中心差分、float64 和相对误差检查解析梯度；知道步长 `h` 的取舍，知道有限差分只是检查而不是训练。
- 用数值稳定的 softmax 和交叉熵，把 logits 变成 next-token 损失；会算逐位置 loss、平均 loss 和困惑度（perplexity，PPL）。
- 把 GELU 从第 1 章的 tanh 近似换成精确 `erf` 形式，记录输出差异和模型 logits 差异。
- 3.1 只做评估并给出 loss 对比；3.2 产生 `stage2`，3.3–3.8 从 `stage2` 开始训练，并给出 `architecture-3.N`（训练了哪些参数）和 `loss-3.N`（损失曲线）。

## 前置与交接

- 前置：第 2 章；需要 token id、张量形状和矩阵乘法。导数与链式法则在 3.2 讲，不假设读者已经会。
- 数据：第 2 章的 tokenizer 与 `samples/` 冻结；英文 `the cat sat on the mat` 的 ids 是 `[1, 366, 185, 186, 21, 2]`，中文 `小猫坐在垫子上` 的 ids 是 `[1, 365, 184, 207, 2]`。
- 训练链数据：7 对非冲突 next-token：`366→185`、`185→186`、`186→21`、`21→2`、`365→184`、`184→207`、`207→2`。排除 `1→366` 与 `1→365`（toy stack 只看最后一个 token，无法同时拟合；真实模型需要上下文/注意力）。
- 模型：`GPTConfig(vocab_size=512, d_model=16, n_layers=2, n_heads=2, d_ff=32, max_seq_len=16)`，seed 7，12,928 个参数；旧词表 68 的配置仍用于 5,824 参数和回归。
- 交接：`ch03/end` 是第 4 章起点；本章的 toy stack 和 stage 训练只用于梯度/损失检查，第 4 章换成真实模型反向；优化器第 5 章、训练第 6 章。

## 本章流程

3.1 的主线是：**第 2 章随机权重 → 定义“变好” → 单样例 $-\log p$ → 平均 loss → 标量目标 → 测量第 2 章 → 学习定义 → 扩展阅读 → 3.2**。7 对上的实测：seed 7 `6.247080`、seed 1 `6.226605`、均匀预测 `6.238325`；三组都在 `6.24` 附近，换种子没有让模型学会预测。3.1 不训练，下一节才寻找让 loss 变小的方向。

3.2 起换成 toy stack：

```text
Embedding(512,16) → [LayerNorm(16)] → Linear(16,32) → [GELU] → Linear(32,512)
```

3.2–3.4 没有 LayerNorm/GELU；3.5 插入 LayerNorm；3.6 插入 GELU。输出层始终是 `Linear(32,512)`，权重可以逐节继承。它是教学用工作台，不是 `TinyGPT`，没有注意力、残差和绑定输出。

**训练链**：3.3–3.8 都从 3.2 结尾的 `stage2` 权重开始；3.2 从初始权重训练并产生 `stage2`。3.1 只做评估，不产生 checkpoint，也不进入共享基线。

|节|起始权重|本节架构变化|可训练参数|步数|保存|图|
|---|---|---|---|---|---|---|
|3.1|第 2 章初始权重|`TinyGPT`（12,928 参数）|不训练|0|—|`loss-curve-3.1`、`loss-3.1`、`architecture-3.1`（评估）|
|3.2|初始 toy stack|`Embedding → Linear(16,32) → Linear(32,512)`|只训练输出 Linear；E/W1 冻结|200|`stage2`|`architecture-3.2`、`loss-3.2`；loss `6.238→3.251`|
|3.3|`stage2`|同上|只训练输出 Linear；`Parameter` 包装|200|`stage3`|`architecture-3.3`、`loss-3.3`；loss `3.251→2.237`|
|3.4|`stage2`|同上|Embedding + 两个 Linear 全部可训练|200|`stage4`|`architecture-3.4`、`loss-3.4`；loss `3.251→1.857`|
|3.5|`stage2`|插入 `LayerNorm(16)`|Embedding + LN + 两个 Linear|200|`stage5`|`architecture-3.5`、`loss-3.5`；loss `3.247→0.004`|
|3.6|`stage2`|插入 `GELU`|同 3.5；GELU 无参数|200|`stage6`|`architecture-3.6`、`loss-3.6`；loss `3.249→0.008`|
|3.7|`stage2`|同 3.6；稳定 CE/next-token|全部可训练|200|`stage7`|`architecture-3.7`、`loss-3.7`；loss `3.249→0.008`|
|3.8|`stage2`|同 3.7；最终训练|全部可训练|400|`stage8`|`architecture-3.8`、`loss-3.8`、`16-gradient-check`；loss `3.249→0.002`|

参数量：3.2–3.4 为 25,632（Embedding 8,192 + 隐藏 Linear 544 + 输出 Linear 16,896）；3.5 起加 LayerNorm 32，总计 25,664；GELU 没有参数。3.1 评估的是第 2 章 `TinyGPT`（12,928 参数），不计入 toy stack。训练协议：全批量 7 对、平均交叉熵、固定步长 0.1、最小 SGD、seed 7；3.2–3.6 用临时平均交叉熵，3.7 换成稳定 `softmax_cross_entropy` 并用测试证明数值一致。优化器/训练循环的正式实现仍在第 5、6 章。

3.1 有三张图：$-\log p$ 函数曲线、三组 loss 对比和评估流程，不是训练曲线；3.2–3.8 每节两张 stage 图：`architecture-3.N`（冻结/可训练参数、参数量）和 `loss-3.N`（第 0 步、训练终点、起始 checkpoint）。3.5/3.6 插入新结构后第 0 步可能跳变，图注要标出。机制图另计：3.2 的标量模型/导数/偏导数/张量规则/斜率/链式/自动微分，3.3 的 `Parameter` 容器，3.4 的 Linear/Embedding，3.5 的 LayerNorm，3.6 的 GELU（erf/Φ/φ/GELU 函数图、tanh/精确对照、导数），3.7 的 softmax/next-token/损失梯度，3.8 的梯度检查。

## 小节清单

|小节|标题|这一节做什么|
|---|---|---|
|3.1|[学习与 loss：怎样判断模型变好了](3.1.md)|用第 2 章随机权重、另一组随机权重和均匀预测对比 7 对上的平均 loss；从“概率越低惩罚越大、取对数防下溢、取平均可比”引入 $-\log p$；只定义目标，不训练|
|3.2|[梯度、链式法则与有限差分](3.2.md)|先从输出层单个偏置的试探找方向，再引入导数/偏导数/梯度、链式法则、中心差分与 float64；从初始权重训练输出 Linear 200 步，保存 `stage2`|
|3.3|[Parameter：值、梯度与清零](3.3.md)|`value`/`grad`/`zero_grad`/`numel`；梯度累加与清零；从 `stage2` 包装同一组参数继续训练 200 步，并证明与裸张量对照一致|
|3.4|[Linear 与 Embedding：梯度怎样累加到参数](3.4.md)|$dX$/$dW$/$db$；批次展平；重复 token 的 `index_add_`；从 `stage2` 开始训练 Embedding + 两个 Linear，保存 `stage4`|
|3.5|[LayerNorm 的反向](3.5.md)|均值/方差耦合、两个修正项、`dgain`/`dbias`；从 `stage2` 插入 LayerNorm 并训练 200 步，保存 `stage5`|
|3.6|[GELU：从 tanh 近似到精确式](3.6.md)|精确 `erf` 形式与导数；与第 1 章 tanh 近似的输出差异；从 `stage2` 插入 LayerNorm+GELU 并训练 200 步，保存 `stage6`|
|3.7|[Softmax 交叉熵与 next-token 目标](3.7.md)|稳定 softmax、交叉熵、$(p-\operatorname{onehot})/N_t$、shift、逐位置 loss、平均 loss 与 PPL；从 `stage2` 换成稳定 CE 并训练 200 步，保存 `stage7`|
|3.8|[梯度检查、全章验收与交接](3.8.md)|统一有限差分检查、常见错误、从 `stage2` 最终训练 400 步、全量测试与第 4 章交接|

8 个小节均已上线。

## 涉及代码

```text
ch03/
├── README.md          # 章节总览、训练链、小节清单、写作流程
├── sections/          # 8 个小节的计划
├── start/             # 已建：ch02/end 的副本 + Parameter/backward/losses 空壳 + 3 个红测试
└── end/               # 3.1–3.8 完成；含 stage 2–8 训练与图
    ├── src/llm101/
    │   ├── loss_report.py  # 3.1 的固定权重评估
    │   ├── parameters.py   # 3.3 的 Parameter 容器
    │   ├── next_token.py   # 7 对固定 next-token 数据
    │   ├── layers.py       # Linear/Embedding/LayerNorm/GELU 反向已完成
    │   ├── losses.py       # 3.7 稳定 softmax 交叉熵与梯度
    │   ├── gradcheck.py    # 有限差分与相对误差（测试工具）
    │   ├── model.py        # 3.3 完成 .value 适配与 parameters() 迁移
    │   └── attention.py    # 不改；不新增 backward
    ├── scripts/
    │   ├── loss_report.py           # 3.1：只评估
    │   ├── train_stage.py           # 3.2–3.8 的 stage 2–8
    │   ├── render_stage_figures.py  # architecture-3.N / loss-3.N
    │   └── show_gradients.py        # 3.2–3.8 机制输出
    ├── tests/
    └── artifacts/stages/            # 本地 metrics-stage-N.jsonl（忽略提交）
```

- 修改：`parameters.py`、`layers.py`；新增 `next_token.py`、`loss_report.py`、`losses.py`、`gradcheck.py`、`scripts/loss_report.py`、`scripts/train_stage.py`、`scripts/render_stage_figures.py`、`scripts/show_gradients.py`；`model.py` 只做 `.value` 适配与 `parameters()` 迁移；`attention.py` 不改。
- 复用：第 2 章的 `tokenizer.py`、`samples/`、`GPTConfig` 和 `TinyGPT.forward`。
- 不新增：注意力/block/整模型反向、优化器、训练循环、真实语料。

## 本章验收

- 能复述 3.1 的 loss：seed 7 `6.247080`、seed 1 `6.226605`、均匀 `6.238325`；能解释 $-\log p$ 的三个设计理由，以及为什么目标必须是一个标量、为什么越小越好。
- `cd ch03/end && uv run pytest -q` 全部通过；3.8 完成时是 113 passed。
- 各层的解析梯度与 float64 中心差分一致；`Linear`/`Embedding`/`LayerNorm`/`GELU` 的输入梯度和参数梯度都检查。
- GELU 精确式与第 1 章 tanh 近似的输出最大差小于 2e-3（记录实际值）；非 GELU 层的前向计算与第 2 章一致（`atol=1e-6`）。
- 交叉熵对 logits 的梯度与有限差分一致；单句 next-token loss 与手算一致；逐位置 loss、平均 loss 与 PPL 可复算。
- 3.1 跑 `scripts/loss_report.py`；`train_stage.py --stage 2` 到 `--stage 8` 都能跑；3.2–3.8 已实现；每节都有对应的图；3.3–3.8 的曲线从 `stage2` 开始，3.8 为 400 步。
- 第 1 章配置的参数量仍为 5,824；词表 512 的配置仍为 12,928；toy stack 3.2–3.4 为 25,632，3.5 起 25,664。
- `ch02/end` 的 73 项测试仍通过；根目录测试与 `uv run mkdocs build --strict` 通过。

## 本章的实现取舍

- **从 loss 的定义开始，不先给公式**：3.1 先问“怎样算变好”，再给“概率越低惩罚越大、取对数防下溢、取平均可比”三个要求，最后落到 $-\log p$；这样读者知道公式服务什么，而不是突然看到一个对数。
- **共享 `stage2` 基线**：3.3–3.8 都从 3.2 结尾的权重开始，便于比较每节新增结构/参数的效果；不是逐节累积续训。真正的续训在第 10 章。
- **最小 SGD 只是 stage 脚手架**：`train_stage.py` 用固定步长和 `p.value -= lr * grad` 让损失曲线动起来；3.2 的梯度在局部变量里，3.3 起放进 `Parameter.grad`。优化器、状态、调度和第 6 章训练循环不在本章库代码里。
- **toy stack 不是 `TinyGPT`**：它只看最后一个 token，没有注意力/残差/绑定输出；这样可以在第 3 章不实现注意力反向的前提下训练和画曲线。真实模型的反向在第 4 章。
- **Linear 与 Embedding 合在一节**：两者都是“参数表 + 梯度累加”，但方式不同：`Linear` 的 `W` 被所有位置共享，`Embedding` 只更新被查到的行。把两者放在一起对比，比拆成两节更能看清“梯度怎样落到参数上”；`LayerNorm` 和 `GELU` 的导数更长，各自独立成节。
- **精确 GELU 是唯一改变已有层前向数值的地方**：tanh 近似在第 1 章够用，但第 3 章要写导数，精确 `erf` 形式让函数名与实现一致。差异用测试和正文记录；旧 `ch01-logits.json` 不重新生成，也不调整容差；3.6 记录实测最大差 `1.788e-07`。
- **float64 检查，float32 模型**：差分需要足够的有效数字；模型保持第 1、2 章的 float32 和 0.02 初始化。
- **保留 `gain` 命名和 0.02 初始化**：第 1 章 API 是基线；第 8 章才换初始化并放大模型。

## 本章不做什么

- 不实现注意力、block 或 `TinyGPT.backward`（第 4 章）；本章只到层和损失。
- 不在库代码里实现优化器或训练循环；第 5、6 章才做。`train_stage.py` 的最小 SGD 只是 stage 检查脚手架。
- 不接 TinyStories、不换 8192 词表（第 7 章）；tokenizer 与 `samples/` 冻结。
- 不缩放模型、不换 `Linear` 初始化（第 8 章）。
- 不加入 `<pad>`，不实现 padding 或 padding mask；本章固定序列不补齐。
- 正文实现不使用 autograd、`torch.nn` 模块或 `torch.optim`；所有梯度手写。测试可以用 `torch.nn.functional` 作为参考实现。
- 不做 KV cache、推理或生成（第 9 章）。
