# 课程重构计划：快照链

记录日期：2026-11-23；最近调整：2026-12-19。状态：**第 1、2 章已完成；第 3 章 3.1–3.8 已完成；第 4 章 4.1 已完成，4.2–4.6 规划中；第 4–11 章按 §5 执行，本文件仍是可调整的规划草案。**

> 本文件记录的是目前讨论的结论，不是最终决定。章节划分、目录命名、模型规模、页面形式都可能在实现过程中调整；不要把它当成不可变的规范。每次调整请同步修改相关段落，并在末尾“修订记录”追加一条，避免文档与实际代码不一致。

本文件汇总目前的课程结构设想，供以后回顾。当前仓库里的 `src/`、`scripts/`、`tests/` 仍是旧的“先实现、再补文档”形态；`ch01/`、`ch02/` 已落地，`ch03/` 已落地 3.1–3.8（`start/` 脚手架、`end/` 的 loss 评估、stage 2–8 训练与图），`ch04/` 已有章节入口、README、4.1–4.6 规划和 4.1 的 `start/`/`end/`、正文与图，4.2–4.6 待写，`ch05/` … `ch11/` 待建，`final/` 由 `ch11/end` 产生。

## 1. 教学目标的变化

旧路线是“先讲 tokenizer、手写梯度、注意力，最后才拼出模型”，读者要读到第 5 章才见到一个能跑的 transformer，前置太长，也看不到全貌。

新路线：**第 1 章先搭出完整但很小的 decoder-only transformer，用 SVG 图、命令行输出和测试把每一步的输入、输出与形状展示出来；之后按“会学习 → 真实数据 → 放大 → 生成 → 限时训练 → 评估”加细节，最终收敛到 `final/`。**

全书分四段：第 1–2 章建立前向与 tokenizer；第 3–6 章讲梯度、优化器和训练循环；第 7–8 章接真实语料并放大；第 9–11 章做生成、限时训练和评估。第 1 章的代码是最终代码的雏形，后续章节只做增量。

## 2. 目录结构

```text
ch01/start/   ch01/end/
ch02/start/   ch02/end/
...
ch11/start/   ch11/end/
final/                    # 与 ch11/end 逐字节一致
```

- `start/`：上一章 `end/` 的完整副本，加上本章脚手架——新模块的空壳（函数体 `raise NotImplementedError`）、本章要跑通但此刻是红的新测试、以及写明“本章目标 / 先跑哪个测试 / 阅读顺序”的 README。
- `end/`：本章完成态，测试全绿，可作为下一章 `start` 的来源。
- `ch01/start/` 没有上一章，只包含工程脚手架：`pyproject.toml`、空包、第 1 章会失败的测试、README。
- `final/` 是最后一章 `end/` 的副本，作为可分发成果。

## 3. 已定决策

以下十七项是目前采纳的方案；若后续实验或读者反馈暴露问题，可以再改，改动时同步更新本章节与修订记录。

1. 目录名用 `start/` 与 `end/`，避免与根目录的 `final/` 混淆。
2. `uv.lock` 只保留在仓库根和 `final/`；各章 README 用 `uv sync`（不带 `--locked`），避免 22 份锁文件副本淹没历史。
3. **不做 web server，也不做浏览器前端。** 第 1 章用 SVG 图、`show_placeholder.py` 的命令行输出和 `pytest` 展示数据流；原理在 1.1–1.8 已经足够清楚，不需要再实现一套逐层 API/页面。后续章节如果确实需要交互，再单独评估，不作为第 1 章的交付物。
4. CI 运行根目录测试和每个 `end/` 的测试（共用一套环境，`PYTHONPATH` 指向各快照）；`start/` 不跑测试，只由 `scripts/check_snapshots.py` 校验核心库文件与上一章 `end/` 一致；`final/` 与 `ch11/end` 逐字节一致。
5. 第 1 章采用与 `final/` 相同的核心模块划分（`tokenizer`、`layers`、`attention`、`model`），只是暂时只有 `forward`；`placeholder` 等章节专用文件不进入 `final/`。
6. 第 1 章不引入 HTML/JS/CSS 或前端构建步骤；图放在 `docs/assets/ch01/`，运行示例由命令行脚本输出。
7. **术语不提前出现。** 专业术语第一次出现不得早于具体介绍并实现它的那一章。在此之前，要么不使用该术语、也不提及相关内容，要么用通俗语言简单描述，并明确告诉读者后续会在哪一章介绍。第 1 章内部按小节执行同一规则：正文只使用本节或更早小节已经介绍过的术语；代码标识符可以照实展示，但要说明它对应哪件事。小节清单与导航是路线图，可以提前列出标题，正文不能假定读者已经认识这些名字。
8. **术语译名与术语表。** 有通用中文译名的术语第一次出现时附上中文译名；有多种通用译法的全部列出（例如 tokenizer：分词器、标记器、词元切分器）。transformer 这类没有公认译名的术语不强译，保留原文。缩写与符号第一次出现时写出完整单词（如 `<bos>` = beginning of sequence）。书末维护术语表 `docs/glossary.md`：按首次出现顺序列出术语、中文译名、一句话说明，并链接到详细介绍或实现它的小节；每写完一节，把新术语补进表中。
9. **图解、例子与数学补充。** 结构、数据流、矩阵或多阶段变化能说明问题的概念与计算，各配 SVG 图；只承载一条公式、删掉也不损失信息的图不画。完整图规则见 `docs/figures.md`。给出至少一组输入/输出例子（可运行的代码或可手算的数值）。数学补充只写大学及以上的内容；大学之前的数学（取余、基础向量/矩阵运算等）不解释，除非本节特别注明。没有需要补充的数学就不写这一节。图放在 `docs/assets/chNN/`，文件名用“序号-语义名”（如 `16-attention-pipeline.svg`）；架构图用 `architecture-N.svg`。
10. **可运行检查点。** 第 1 章每节结束都必须有一条能跑的管线：用同一个示例输入，展示本节改动后的完整输入→输出与过程；未实现的组件用简单占位，架构图标出真组件与占位组件。第 2 章起每章至少有一个章末端到端命令/测试，节内是否画管线按需。详见第 12 节。
11. **Python 代码必须带严格类型注解。** 正文、示例和章节代码里的每个函数/方法都要写参数与返回注解（包括 `-> None`）；示例与真实代码保持一致。`tests/test_docs_examples.py` 会扫描 `docs/**/*.md` 的 Python 代码块。
12. **概念本质与扩展阅读。** 概念在最早需要它的章节引入，先讲本质（如 tensor 是多维数组：标量、向量、矩阵都是它的特例）；有重要新概念的章节在最后加“扩展阅读”，讲为什么需要它、没有它会怎样。
13. **本节需要实现的函数、参考实现与逐函数示例。** 只要求读者实现最终算法相关部分（进入累计库、被后续章节或最终模型使用）；示例、冻结基线、手写占位和一次性脚本直接给完整代码，不设空壳和独立参考实现块。对最终算法相关的函数，按教科书式逐函数介绍：函数名、如何被使用、输入输出、输入输出样例、带注释的签名；不使用表格。函数有独立概念小节时，介绍放进该小节，不要集中堆在节首。再给参考实现；最后逐个函数给实际结果与解释，必要时配矩阵/多阶段图；能用公式表达的，先给矩阵/张量公式，再给代数式或逐元素展开。
14. **教科书式写作风格。** 全书按 `STYLE.md` 执行：新概念与专有函数逐个介绍；复杂实现与算法给编号步骤、最小例子、中间结果和图例；每节按“概念 → 函数 → 分步分析 → 参考实现 → 结果”组织。
15. **概念的引入时机。** 概念只在读者能理解其意图时引入；判断标准与反例见 `STYLE.md` 的“引入时机”；第 1 章的逐项审计见第 13 节。
16. **第 1 章 API 是基线。** 后续章节保留 `ch01/end` 的公开接口和数值语义；`final/` 只作算法参考，第 11 章再由 `ch11/end` 重新生成。允许的数值“毕业”只有第 3 章的精确 GELU 和第 8 章的初始化，且必须附差异测试与文档说明。
17. **章节专用文件不进入累计库。** `placeholder.py`、演示脚本、该章测试和教学语料属于章节专用；`start/` 可以删除上一章的章节专用文件，但要在 README 和快照清单中列出。

## 4. 连续性规则

- **第 1 章 API 是基线。** 后续章节保留 `ch01/end` 的公开接口和数值语义；同名模块只增语义，不重写 `forward` 的返回结构。`final/` 只作算法参考，第 11 章再由 `ch11/end` 重新生成。
- **允许两处数值“毕业”。** 第 3 章把 `GELU` 从 1.5 的 tanh 近似换成精确 `erf` 形式，并附输出差异测试；第 8 章放大维度时把 `Linear` 初始化从 `0.02` 换成 `sqrt(2/(in_features+out_features))`，并说明理由。其他前向数值变化必须单独提案，不得静默发生。
- **必须重构时附带等价性测试。** 第 2 章换 tokenizer 的等价性定义为：同一 `GPTConfig`、同一 seed、同一手写 id 序列的 logits 回归（证明模型代码没变），加上 tokenizer 契约测试（`encode`/`decode`/`vocab_size`/`bos_id`/`eos_id`、未知字符、特殊 token、往返）；不以“同一文本的新旧 token id”作等价。
- **章节专用文件与累计库分开。** `placeholder.py`、`show_placeholder.py`、`render_architecture.py`、该章的演示测试和教学语料属于章节专用；`start/` 可以删除上一章的章节专用文件，但必须在 README 和快照清单中列出。累计库核心是 `src/llm101/` 中跨章使用的模块（`tokenizer`、`parameters`、`layers`、`attention`、`model`、`losses`、`optim`、`training`、`corpus`、`checkpoint`、`inference`）。
- 每章 `start/README.md` 固定写三段：本章要做什么、先跑哪个失败测试、按什么顺序读代码。
- 每章 `end/README.md` 固定写：本章新增了什么、怎么验证、下一章的入口在哪。
- 章节目录里的 `pyproject.toml` 保持同一份模板；`uv.lock` 只保留根目录和 `final/`。

## 5. 章节清单

全书按“看得见的前向 → 会学习 → 真实数据 → 放大 → 生成 → 限时训练 → 评估”推进。第 1、2 章已完成；第 3 章已有 8 个小节的计划；第 4–11 章按下表执行。每章的大纲页在 `docs/course/chNN/index.md`，列出目标、前置、小节、代码和验收；小节页面随写作上线。

### 第 1 章 看得见的 transformer

- `start/`：工程脚手架 + 三个失败测试（输出形状、因果掩码、上下文上限）。
- `end/`：`tokenizer.py`（字符级）、`parameters.py`（第 3 章的占位空壳，本章不导入）、`layers.py`（`Linear`、`Embedding`、`LayerNorm`、`GELU`，只有 `forward`）、`attention.py`（`MultiHeadSelfAttention`，只有 `forward`）、`model.py`（`GPTConfig`、`TransformerBlock`、`TinyGPT`，只保留 `forward`）、`placeholder.py`、`scripts/show_placeholder.py`、`scripts/render_architecture.py`。
- 小节：`ch01/sections/1.1.md`–`1.9.md` 已全部完成，正文在 `docs/course/ch01/`。
- 验收：`ch01/end` 的 39 个测试全绿；`show_placeholder.py --stage 7` 输出与 `TinyGPT.forward` 一致；改后段 token 不影响前段注意力输出；1.9 只做验收、小结与交接。
- 本章不做什么：不换 BPE、不做反向传播、不训练、不读真实语料、不做网页。

### 第 2 章 真正的 tokenizer

- 小节：2.1–2.7，计划与验收在 `ch02/sections/`；2.1 是起点（固定示例、第 1 章基线、三个红测试），2.2–2.6 各讲一个机制，2.7 接回模型并收尾。详见 §14–15。
- `start/`：`ch01/end/` 的副本，删除第 1 章专用文件（`placeholder.py`、`show_placeholder.py`、`render_architecture.py`、`test_placeholder.py`），把 `tokenizer.py` 换成 BPE 空壳，保留 `test_structure.py`，新增 `samples/` 与三个红测试。
- `end/`：`tokenizer.py`（BPE）、`samples/`、`scripts/show_tokenizer.py`、`scripts/tokenizer_report.py`、`tests/test_tokenizer.py`、`tests/test_report.py`、`tests/test_regression.py`、`tests/data/ch01-logits.json`。
- 增量：`tokenizer.py` 换成 BPE；提供 `BPETokenizer.train`、`encode`、`decode`、保存/加载；`GPTConfig.vocab_size` 来自教学词表（目标约 512，实际由语料决定，不要求精确值）。
- 内容：从 Unicode 码点出发的合并；英文空格与中文无空格的处理；联合词表；`<unk>`/`<bos>`/`<eos>`；词表大小、压缩率、OOV 与序列长度；建立英中教学语料（各 200 行，自写，CC BY 4.0），供第 2–6 章使用。
- 契约：`encode`/`decode`/`vocab_size`/`bos_id`/`eos_id` 行为不变；构造/训练/加载接口可以不同，但要提供 `train`/`save`/`load`；词表顺序固定为特殊 token → 初始码点（字典序）→ 合并结果；`decode` 默认跳过特殊 token，未知码点编码成一个 `<unk>`，往返对未知字符有损（与第 1 章一致）；`<pad>` 暂不加入，直到真正实现 padding。
- 等价性：固定 `GPTConfig`（68）、seed 和手写 id 的 logits 回归（证明模型代码没变）；tokenizer 契约测试；tokenizer 与模型 `vocab_size` 一致性测试。回归 golden 从 `ch01/end` 生成，不用新文本 id。
- 验收：英文/中文往返；未知字符；特殊 token；合并示例；新词表下 `TinyGPT` 前向形状正确；教学语料可由固定文件重复得到；`show_tokenizer.py --stage 1` 到 `--stage 7` 可跑。
- 不做什么：不接 TinyStories；不做 8192 词表（第 7 章）；不加 `<pad>`；不做字节级 BPE；不训练。

### 第 3 章 参数、层与手写梯度

- 小节：3.1–3.8。3.1 已完成（学习与 loss：第 2 章随机权重 vs 另一组随机权重/均匀预测；$-\log p$、平均 loss、标量目标；只评估不训练）；3.2 已完成（从输出层单个偏置的试探进入导数/链式法则/有限差分，训练输出层 200 步并产生 `stage2`）；3.3 已完成（`Parameter` 容器、层迁移、前向等价与 stage3）；3.4 已完成（`Linear`/`Embedding` 反向、展平/散射累加与 stage4）；3.5 已完成（`LayerNorm` 修正项与 stage5）；3.6 已完成（精确 GELU 与 stage6）；3.7 已完成（稳定 CE/next-token 与 stage7）；3.8 已完成（梯度检查、最终 400 步训练、验收与交接）。3.1 给出评估流程与 loss 对比；3.2–3.8 每节给出 `architecture-3.N`/`loss-3.N`。计划与验收在 `ch03/sections/`，详细设计与概念审计见 §16–17。
- `start/`：`ch02/end/` 的副本，删除第 2 章专用的 `show_tokenizer.py`、`tokenizer_report.py` 及其演示测试；保留 `baseline.py`（`test_regression.py`/`test_linked_encode.py` 复用固定样例常量）、tokenizer、`samples/`、模型与层；新增 `losses.py` 空壳、`layers.py` 的 `backward` 空壳、完整的 `gradcheck.py`、`scripts/train_stage.py`/`scripts/render_stage_figures.py` 空壳和 3 个红测试（`TODO 3.3`/`3.4`/`3.7`）。
- `end/`：`parameters.py`、`layers.py` 的四个 `backward`、`losses.py` 的稳定 softmax 交叉熵、`gradcheck.py`、`scripts/train_stage.py`、`scripts/render_stage_figures.py`、`scripts/show_gradients.py`；`model.py` 的 `parameters()` 做 `Parameter` 类型迁移、`forward` 做 `.value` 适配；`attention.py` 不需要改；两者都不新增 `backward`；新增 `tests/test_parameters.py`、`test_manual_gradients.py`、`test_losses.py`、`test_stage_training.py`，更新 `test_layers.py` 与 `test_regression.py`。
- 契约：`Parameter(value, grad, zero_grad, numel)`；`Linear.backward(dout) -> dx`、`Embedding.backward(dout) -> None`、`LayerNorm.backward(dout) -> dx`、`GELU.backward(dout) -> dx`；`softmax_cross_entropy(logits, targets) -> (loss, dlogits)`；`gradcheck.finite_difference(tensor, function, h=1e-6)` 是测试工具。`LayerNorm` 保留 `gain` 命名；初始化保持 0.02。
- 数值：GELU 从 1.5 的 tanh 近似换成精确 `erf` 形式，附 GELU 输出差异测试、非 GELU 层前向等价测试和旧 logits 回归容差说明；其余前向数值不变。
- 验收：能复述 3.1 的 loss 数字与 $-\log p$ 的设计理由；各层解析梯度与 float64 中心差分一致；GELU 新旧输出差 <2e-3；交叉熵梯度与有限差分一致；单句 next-token loss 与手算一致；参数量 5,824/12,928/25,632/25,664；3.1 跑 `loss_report.py`，`train_stage.py --stage 2`–`8` 可跑，3.3–3.8 从 `stage2` 开始，每节有对应图；`ch03/end` 全绿，`ch02/end` 的 73 项仍通过。
- 不做什么：不实现注意力/block/整模型反向（第 4 章）；不执行优化或训练循环（第 5、6 章）；不接真实语料（第 7 章）；不加 `<pad>`；不使用 autograd。

### 第 4 章 注意力、block 与整模型反向

- 增量：注意力 `backward`（softmax 雅可比、因果 mask、多头、输出投影）；`TransformerBlock.backward`（残差、Pre-LN、MLP）；`TinyGPT.backward`（final norm、绑定输出头的梯度累加）；内部缓存与第 1 章返回的 cache 共存。
- 内容：前向只做一页回顾，不重讲 Q/K/V、缩放和 mask；重点讲梯度形状、mask 的零梯度、多头合并、绑定权重。
- 验收：注意力全参数有限差分；block/整模型 tiny config 全参数有限差分；未出现在输入里的 token 只从输出头得到梯度；改未来 token 不影响过去。
- 不做什么：不缩放（第 8 章）；不优化、不训练。

### 第 5 章 优化器

- 增量：`optim.py` 的 SGD、AdamW（偏差修正、decoupled weight decay、epsilon、`state_dict`）；全模型梯度裁剪；可选 warmup/学习率调度的动机与取舍。
- 验收：AdamW 单步与手算一致；状态往返后行为一致；裁剪后的全局范数正确。
- 不做什么：不接数据、不跑训练循环；不引入最终模型尺寸。

### 第 6 章 训练循环

- 增量：`training.py` 的内存采样器与 `train_step`；next-token shift、所有位置平均损失、验证 loss/perplexity；loss 曲线、梯度范数、学习率、吞吐量等诊断；过拟合一个小批次的 sanity check。
- 数据：第 2 章的教学语料；第 1/2 章的小配置；不依赖外部语料。
- 验收：固定 seed 可复现；小模型 loss 下降；验证 PPL 可计算；小批次可过拟合。
- 不做什么：不引入 int32/mmap `TokenStream`（第 7 章）；不做 checkpoint/续训/限时（第 10 章）；不用 5M 模型。

### 第 7 章 真实语料与最终 tokenizer

- 增量：`corpus.py`、`scripts/download_datasets.py`、`scripts/prepare_training_data.py`、`scripts/compare_tokenizers.py`；固定修订号与 SHA-256；中文归档的哈希切分；去重/过滤；语言配比观察；完整字符表 + 512 篇/语言 reservoir 合并训练；BPE 8192；轻量预切分 A/B 与字节级 C 参照；并行编码；int32 `TokenStream`；`comparison.json` 与 tokenizer/experiment manifest；许可讨论。
- 内容：故事边界与 `BOS`/`EOS`；随机窗口跨故事；无语言控制 token；token 预算与语言覆盖计数；tokenizer 压缩率、覆盖率/fertility 与 OOV；语言配比只观察，不下采样。
- tokenizer 方案（7.4–7.5 做 A/B/C，A/B 是预切分实验，C 是字节级参照）：
  - **A（第 2 章基线）**：码点级 BPE，无预切分；空格是普通码点，可能跨空格合并。
  - **B（推荐默认）**：码点级 BPE + 轻量预切分：按字母/数字块、标点和空白切块，空格附着到后一块，只在块内合并；训练和编码必须使用同一规则。中文连续汉字作为一个块，再在块内 BPE；不做英文词级分词。
  - **C（行业参考/备选）**：byte-level BPE + 预切分；只作为对照，不默认采用。字节级天然覆盖任意 UTF-8，OOV 为 0，不与 A/B 的覆盖率/OOV 同表比较；C 只在 8192 预算下评估，若不如 A/B 就拒绝，不把词表变更留到第 8 章。
  - 不做英文词级分词、词干化/lemmatization，也不引入 jieba/spaCy 式分词；这些都不是现代 decoder-only LLM tokenizer 的主流做法。
  - 选择依据：固定 token 预算下的分语言压缩率、fertility、覆盖率/OOV、序列长度和实现复杂度；正式下游 loss/PPL 留给第 10/11 章。A/B/C 各方案结果写入 `data/processed/tokenizers/comparison.json`，选择理由和 tokenizer 路径/SHA-256 写入 tokenizer manifest。默认采用 B，若 A 在指标上更好则保留 A；C 只作参照，不静默切换方案。
- 验收：tokenizer manifest 与 experiment manifest 可复现；token 数与词表尺寸记录；抽样解码正确；`TokenStream` 批次形状正确；预切分 A/B/C 比较产物、tokenizer manifest 与最终选择有记录；许可说明齐全。
- 不做什么：不训练（第 10 章）；不缩放（第 8 章）；不在第 2 章引入预切分。

### 第 8 章 缩放与预算

- 增量：最终 `GPTConfig`（`d_model=256`、4 层、4 头、`d_ff=1024`、上下文 128、`vocab=8192`）；参数量 5,289,472；每 token FLOPs、激活内存、批次大小与上下文成本；`Linear` 初始化从 0.02 换成 `sqrt(2/(in_features+out_features))`；`GPTConfig` 校验；最终配置的抽样梯度检查。
- 内容：为什么 4 层/256 宽/4 头/4C/128 上下文；放大后 Pre-LN、初始化和梯度裁剪的关系；不再重复 1.8 的权重绑定与参数量基础。
- 验收：参数量与理论值一致；一次前向/反向的 CPU 时间与内存估算；最终配置抽样梯度检查；tiny config 全参数有限差分仍通过。
- 不做什么：不跑完整 1/3/5 小时训练（第 10 章）；不换 tokenizer。

### 第 9 章 推理与生成

- 增量：`inference.py`、`scripts/generate.py`；贪心、temperature、top-k、`EOS` 停止、上下文截断；固定 seed 可复现；用第 6 章的小模型对比随机权重与训练后权重。
- 内容：为什么每步重算上下文；KV cache、top-p、beam search 为什么不在主线；生成样例只用于观察，不作为评测。
- 验收：temperature=0 确定性；top-k 截断；EOS 停止；prompt 往返；生成不依赖 autograd。
- 不做什么：不做 KV cache/top-p/beam；不做网页；不跑长训练。

### 第 10 章 限时训练、checkpoint 与续训

- 增量：`checkpoint.py`、`scripts/train_model.py`；按时长停止、信号安全保存、`--resume`；`metrics.jsonl`、`run_manifest.json`、`last.pt`、`best-model.pt`、`model-<h>h.pt`；用第 9 章 `generate` 产出 `samples-<h>h.json`；固定提示词；实验协议。
- 数据/配置：第 7 章语料与 tokenizer，第 8 章最终配置。
- 验收：短跑产出全部 artifact；续训后行为与不中断运行一致；样例 JSON 可复现；不要求 1/3/5 小时全跑。
- 不做什么：不重讲优化器/训练循环；不做评估方法论（第 11 章）。

### 第 11 章 实验、评估与发布

- 增量：`results.md`、评估方法、许可说明、`ch11/end` 即 `final/`；1/3/5 小时同一轨迹比较；固定验证窗口；分语言 PPL；多 seed/采样方差；固定提示词人读样例；记忆/污染/局限；后续方向。
- 验收：结果可用 `ch11/end` 重算；`final/` 独立 `uv sync` 与 `pytest` 通过；许可与“不是什么模型”写清楚；给出后续课程方向。
- 不做什么：不做指令微调/RLHF/分布式训练；不发布未复核许可的权重。

## 6. 第 1 章详细设计

- 词表：字符级 68 个 token（大小写字母、空格、常用标点、`BOS`/`EOS`），任意英文可输入。
- 结构：2 层 Pre-LN decoder-only，`d_model=16`、2 头（每头 8 维）、`d_ff=32`、上下文 16，可学习绝对位置，共享输入/输出嵌入。
- 规模：5,824 个参数；float32 权重约 23 KiB。刻意保持这么小，是为了让每层的张量能一屏放下、数值可以手算核对；第 8 章再把维度提到 `d_model=256`、4 层，并说明每一步放大了什么。
- 权重：固定 seed 随机初始化，只有 forward。图注和命令行输出必须写明“输出是噪声，看的是结构与数据流”，避免读者误以为模型已经会说话。
- 展示方式：1.3–1.8 的 SVG 图 + `show_placeholder.py --stage N`；不实现逐层 API、服务器或网页。
- 测试：`tests/test_structure.py`（形状、掩码、上下文上限）和 `tests/test_placeholder.py`；不新增 `test_api.py`，不依赖 Node。

## 7. 数据与许可边界

- 第 1 章使用内置的 6 行示例；第 2 章建立英中教学语料（数百条，自写或明确许可），供第 2–6 章使用，不嵌入任何数据集原文，避免把 CDLA-Sharing 内容带进代码仓库。
- 第 7 章起接入真实语料：英文 `roneneldan/TinyStories`、中文 `52AI/TinyStoriesZh`，沿用现有 SHA-256 固定与哈希切分，并补去重/过滤、语言配比观察和 token 预算。
- 第 7 章开始讨论数据许可；权重再发布仍需先完成上游许可复核，在结论明确前只发布代码与文档。

## 8. 工程约束

- 每个 `end/` 可独立 `uv sync`（不带 `--locked`）并 `pytest`。
- 所有 import 放在文件顶部；正文示例代码块把 import 放在块顶部，函数、条件分支或循环内不写局部 import。新增代码避免在函数内部定义函数；可复用逻辑提到模块级私有函数。
- 快照只含代码、测试、脚本、`pyproject.toml` 与 README；不含 `data/`、`artifacts/`、`site/`、`.venv/`。
- 新增 `scripts/check_snapshots.py`：校验 `chNN/start` 与 `ch(N-1)/end` 的累计库核心文件一致；章节专用文件、README、新空壳/红测试按清单允许差异；`final/` 与 `ch11/end` 逐字节一致；对每个 `end/` 运行测试。
- CI 增加章节矩阵：根目录测试、每个 `end/` 测试、`scripts/check_snapshots.py`、文档示例注解检查；`start/` 只做快照校验，不跑测试。
- 体积估算：每份快照约 450 KB 文本、约 5 千行；23 份合计约 10 MB，Git 增量压缩后更小。
- 第 1 章不放前端静态资源，也没有服务器启动步骤；`docs/` 只放说明页和 SVG 图，所以站点不需要额外构建步骤。

## 9. 与现状的关系

- 现有 `src/`、`scripts/`、`tests/` 是旧实现，作为各章 `end/` 的算法来源，不再继续演进；章节快照是正文的唯一代码权威。
- 现有 `docs/course/*.md` 按新章节拆分：`bpe.md`→第 2 章，`manual-gradients.md`→第 3 章，`causal-attention.md`→第 4 章，`transformer-model.md`→第 1 章前向 + 第 8 章缩放，`training-loop.md`→第 6/10 章，`inference.md`→第 9 章，`experiment-protocol.md`→第 10 章，`results.md`→第 11 章。对应章节上线后旧页删除或改成跳转。
- `roadmap.md` 改为章节索引，与新顺序一致。
- 现有根目录 `final/` 只作算法参考；第 11 章由 `ch11/end` 重新生成，已发布的 1/3/5 小时结果标注为旧实现结果，或由第 11 章重跑。
- 代码已收敛为单一中英混合模型，章节计划沿用这一结论，不再保留纯英文或纯中文训练路径。

## 10. 交接清单

截至 2026-11-29 的状态：

- 第 1 章已完成：`ch01/start/` 是脚手架（3 个红测试），`ch01/end/` 是完成态（39 passed），正文在 `docs/course/ch01/1.1.md`–`1.9.md`。
- 第 2 章已完成：`ch02/README.md` 与 `ch02/sections/2.1.md`–`2.7.md` 已写；`ch02/start/`、`ch02/end/`（73 passed）、图 2.1-1/2.1-2、2.2-1–2.2-4、2.3-1、2.4-1–2.4-4、2.5-1–2.5-3、2.6-1–2.6-3 与 2.7-1/2.7-2、正文均已落地。
- 第 3 章 3.1–3.8 已完成：`ch03/start/` 是脚手架（3 个红测试，59 passed / 3 failed），`ch03/end/` 的 3.1 loss 评估、stage 2–8、`Parameter`、`Linear`/`Embedding`/`LayerNorm`/`GELU` 反向与稳定 CE 已实现（113 passed）；正文 `docs/course/ch03/3.1.md`、`3.2.md`、`3.3.md`、`3.4.md`、`3.5.md`、`3.6.md`、`3.7.md`、`3.8.md` 与图 `loss-curve-3.1`、`architecture-3.1/3.2/3.3/3.4/3.5/3.6/3.7/3.8`、`loss-3.1/3.2/3.3/3.4/3.5/3.6/3.7/3.8`、`03-scalar-model`、`02-derivative`、`02-partial-x`、`02-partial-y`、`03-tensor-matmul`、`03-tensor-embedding`、`02-gradient-slope`、`03-chain-rule`、`04-autograd-graph`、`05-parameter`、`06-linear-backward`、`07-embedding-scatter`、`08-layernorm-backward`、`12-gelu-phi-erf`、`09-gelu-tanh`、`10-gelu-exact`、`11-gelu-derivative`、`13-next-token`、`14-loss-gradient`、`16-gradient-check` 已落地；3.1 三张图（函数曲线 + 两张评估图）+ 3.2–3.8 的 14 张 stage 图 + 20 张机制图；详细设计见 §16–17。
- `scripts/check_snapshots.py` 尚未实现；CI 仍只跑根目录和 `ch01/end`，还没有章节矩阵。
- 第 1、2 章的正文指针以 §5 为准；第 3 章写作时继续按 `STYLE.md` §10 做指针自检。

第 3 章实施顺序：

1. 读 `ch03/README.md`、`ch03/sections/3.1.md`、本文件 §5 与 §16–17、`ch02/end/README.md`、`STYLE.md`。
2. 从 `ch02/end/` 复制出 `ch03/start/`；删除 `scripts/show_tokenizer.py`、`scripts/tokenizer_report.py`、`tests/test_show_tokenizer.py`、`tests/test_report.py`；保留 `baseline.py`（测试复用固定样例常量）、tokenizer、`samples/`、模型和层；新增 `losses.py` 空壳、`layers.py` 的 `backward` 空壳、完整 `gradcheck.py`、`scripts/train_stage.py`/`scripts/render_stage_figures.py` 空壳和 3 个红测试；写 `ch03/start/README.md`（本章要做什么、先跑哪个失败测试、按什么顺序读代码）。
3. 按 3.1–3.8 顺序写正文与 `ch03/end/` 代码；3.1 先写“学习与 loss”（第 2 章随机权重/$-\log p$/平均/标量目标/三组评估/学习定义），不训练；3.2 写 `gradcheck.py` 并产生 `stage2`，3.3 做 `Parameter`/stage3，3.4–3.6 写各层反向与 stage4–6，3.7 写稳定 CE/stage7，3.8 最终 400 步/stage8 与全章验收。
4. 同步 `docs/course/ch03/index.md`、`mkdocs.yml` 的子导航（页面存在后）、`docs/glossary.md`、`docs/variables.md`；第 3 章的变量单独成节，不覆盖第 1、2 章。
5. 旧 `tests/data/ch01-logits.json` 保留；3.6 只调整回归容差并写明“唯一变化是 GELU”，不重新生成 golden。非 GELU 层的前向等价由 3.3 的固定小张量测试严格保证。
6. 同时补 `scripts/check_snapshots.py` 与 CI 章节矩阵；不要等第 11 章再补。
7. 不实现注意力/block/整模型反向、不执行优化或训练循环、不接真实语料、不加 `<pad>`；这些分别留给第 4、5、6、7 章和真正需要 padding 的章节。

写作约束：第 3 章只加梯度与损失，不改 tokenizer、`samples/`、模型结构或初始化；`ch02/end/` 的公开接口和数值是基线，`final/` 不是；GELU 精确化是唯一允许的数值变化。

## 11. 尚未决定

- KV cache 不进入主线；第 9 章讲清每步重算的成本，KV cache 作为附录或第 12 章扩展，暂不排入 11 章。
- top-p、beam search、指令微调/RLHF、GPU/分布式训练不进入基础主线；第 11 章给后续方向。
- 章节中文标题与固定 URL 命名按 §5 的标题执行；页面统一放在 `docs/course/chNN/`。
- 教学语料的形式已定：自写静态文件 `samples/english.txt`、`samples/chinese.txt`，许可随仓库文字采用 CC BY 4.0；最终条数与字符数在 2.3 写作时按实际统计记录；不把 TinyStories 原文带进第 2–6 章。

## 12. 第 1 章的螺旋编排

目标：每节结束时，读者都能用同一个示例输入跑一遍完整流程，看到本节改动带来的输入→输出变化；还没实现的部分用简单占位组件。第 1 章从第一节起就有可运行的“看得见的程序”，而不是等到 1.7 才见到完整模型。

### 固定示例

- 输入：`the cat sat`（11 个字符；加 `BOS`/`EOS` 后 13 个编号，未超过上下文上限 16）。
- 每节末尾记录：1.1/1.2 是编号、答案编号和字符；1.3–1.6 是编号和最后一个位置的 16 个数字；1.7 是 block 输出的数字；1.8 起是分数、答案和字符。

### 管线随小节增长

每节只出现当时已有的步骤：

- 1.1：文字 → 编号 → 答案（占位）
- 1.2：编号换成真 tokenizer
- 1.3：答案换成每个位置的数字（Embedding）
- 1.4：加入位置
- 1.5：加入调匀/筛选
- 1.6：加入混合
- 1.7：换成 `TransformerBlock`，输出 block 的数字；1.8：整模型输出 68 个分数，再用 argmax 得到答案

后面的步骤在对应小节才出现，不提前画成占位。

### 占位组件（1.1）

|阶段|占位做法|
|---|---|
|文字 → 编号|`ord(ch) % 68`|
|答案|`(sum(ids) * 31) % 68`|
|答案编号 → 字符|`ALPHABET[answer % 26]`，`ALPHABET = "abcdefghijklmnopqrstuvwxyz"`|

这些占位故意简单、确定，读者可以手算；它们只负责让 1.1 跑通，不是教学重点。

### 每节的状态

|节|本节新增/换上的步骤|节末示例输出|
|---|---|---|
|1.1|占位编号、占位答案|11 个编号 → 答案 19 → 't'|
|1.2|`CharacterTokenizer`|13 个编号 → 答案 11 → 'l'|
|1.3|`Embedding`|查表数字（16 个）|
|1.4|位置嵌入|同一编号在不同位置的数字不同|
|1.5|`LayerNorm`、`GELU`|调匀后的数字|
|1.6|因果多头注意力|混合后的数字|
|1.7|`TransformerBlock`（残差、Pre-LN、MLP）|block 输出 `[13,16]` 的数字|
|1.8|完整 `TinyGPT`（两层、残差、共享输出）|68 个分数 → argmax → 字符|
|1.9|验收、小结与交接|同一答案 + 最终检查结果|

1.9 不改模型，也不增加 stage；它只做回顾、测试和交接。

小节顺序沿用现有的 1.2 tokenizer、1.3 embedding；如果要把 embedding 提前到 1.2，只需对调这两节。

### 运行方式

```bash
cd ch01/end
uv run python scripts/show_placeholder.py --stage 1 "the cat sat"
```

- `--stage N` 只使用第 N 节已有的步骤；后面的步骤不出现。
- 每节正文末尾贴 `--stage N` 的实际输出：1.1/1.2 是编号、答案和字符，1.3 起是编号和最后一个位置的数字；输出随实现变化，不手写假数字。

### 架构图

- `uv run python scripts/render_architecture.py --stage N` 生成 `docs/assets/ch01/architecture-<N>.svg`。
- 只画第 N 节已有的步骤；真组件用实线彩色，占位用虚线灰色。后面的组件不提前画。
- 每节正文嵌入本节机制样例管线图和架构图：机制样例图在前，架构图在后；图注写明本节新增的步骤和位置全书统一。

### 新增文件

- `ch01/end/src/llm101/placeholder.py`：占位函数与 `run(text, stage)`；后面的组件在对应小节才调用；所有 import 放在文件顶部，1.1 只走占位分支。
- `ch01/end/scripts/show_placeholder.py`、`ch01/end/scripts/render_architecture.py`。
- `ch01/end/tests/test_placeholder.py`：1.1 的确定性输出、各阶段形状、最终输出与 `TinyGPT.forward` 一致。
- `ch01/end/README.md` 的目录树与阅读顺序补上管线。
- `docs/assets/ch01/architecture-{1..8}.svg`。

### 与现有页面的关系

- 1.1 从“只看脚手架”改为“最小可运行管线 + 脚手架巡览”；第一节就能看到输入→输出。
- 1.2/1.3 已有内容保留，补“本节结束后的管线输出与架构图”；1.2 的示例输入从 17 个字符的 `The little rabbit` 改为 11 个字符的 `the cat sat`（避免超过上下文上限）。
- 1.4 起按“图解 + 例子 + 数学补充 + 本节管线输出 + 架构图”的同一模板写。
- 章节目录、导航、术语表不变；小节标题不变。

## 13. 第 1 章编排审计（概念引入时机）

按 `STYLE.md` 的“引入时机”检查第 1 章。标准：如果本节/本章的管线用不到某个概念，读者就无法判断“没有它会怎样”，应推迟到真正需要它的地方。

### 审计

|概念/组件|现在的位置|第一次真正用到|判断|改动|
|---|---|---|---|---|
|tensor（张量）|1.1|1.3 的 Embedding|1.1 的管线只输出字符，不产生张量|把张量概念和矩阵图移到 1.3；1.1 删掉这两节|
|`<pad>`|1.2|后续真正需要补齐时|本章从不补齐序列|从 1.2 删除；到需要 padding 的章节再讲|
|`Parameter` / `grad`|1.3（已只留 value）|第 3 章反向传播|`Parameter` 的动机是记录调整量，1.3 用不到|第 3 章再引入 `Parameter` 和 `grad`；1.3 的权重直接用张量|
|`Linear`|1.3|1.6 的 Q/K/V、1.7 的 MLP/输出|1.3 的管线只到 Embedding，`Linear` 不改变本节输出|移到 1.6 首次使用；1.7 再用 MLP/输出|
|`parameters()` / 参数量|1.3、1.7|1.7 汇总模型|1.3 不需要|推迟到 1.7|
|批次 / 隐藏状态|已从 1.3 移除|1.7 或训练|—|保持推迟|
|`d_model`|1.3 提及|1.7 的配置|1.3 只用 `C`|1.3 只写 `C`，`d_model` 到 1.7|
|`Embedding`|1.3|1.3 的管线|本节输出就是它|保留|
|`LayerNorm` / `GELU`|1.5|1.7 的 block/MLP|零件本身的意图（调匀、筛选）可独立说明|保留；1.5 要明确它们服务于 1.7 的 block|
|因果注意力|1.6|1.7 的 block|“每个位置参考前面”可独立说明|保留|

### 调整后的编排

- 1.1：文字 → 编号 → 字符；不引入张量。
- 1.2：字符级 tokenizer、`<unk>`/`<bos>`/`<eos>`；不引入 `<pad>`。
- 1.3：张量概念、`Embedding`、`[T]`/`[T, C]`；权重用张量，不引入 `Parameter`/`Linear`。
- 1.4：位置嵌入。
- 1.5：`LayerNorm`、`GELU`（说明它们将用于 1.7 的 block）。
- 1.6：因果注意力，用 `Linear` 做 Q/K/V；把 1.3 的 Linear 手算例子移到这里。
- 1.7：Transformer block：残差、Pre-LN、MLP；1.8：整模型、共享输出、参数量、分数与 argmax。
- 1.8 完成；1.9 只做验收、小结与交接，不再增加 trace/服务器/页面。

### 落地顺序

1. 1.1：删掉张量/矩阵图，保留占位管线和逐函数示例。
2. 1.2：删掉 `<pad>` 段。
3. 1.3：删掉 `Parameter`、`Linear`、`parameters()`；保留张量、`Embedding`、形状和手算查表；小节标题改为“嵌入表与张量形状”。
4. 1.6：引入 `Linear`（Q/K/V）和线性层手算例子。
5. 1.7：引入 MLP 和 block；1.8：引入整模型、共享输出、`parameters()`、参数量和 argmax。
6. 第 3 章：引入 `Parameter` + `grad`，把 1.3/1.6/1.7 的裸张量包起来，并加等价性测试；GELU 换成精确 `erf`，附差异测试。
7. 第 4 章：注意力、block、整模型反向；第 5–11 章按 §5 的新顺序执行。
8. 上述每步同步更新小节计划、README、章节总览、导航、图和测试。

## 14. 第 2 章详细设计与螺旋编排

目标：每节结束时，读者都能用同一对固定样例跑一遍 tokenizer 管线，看到本节改动带来的输入→输出变化；2.7 接回模型并收束全章。第 2 章不重画模型架构图，管线重点是 tokenizer；模型只在 2.7 出现一次。

### 固定示例与基线

- 英文：`the cat sat on the mat`（22 个字符；加 `<bos>`/`<eos>` 后 24 个编号，超过上下文 16）。它是第 1 章 `the cat sat` 的延长，前三个词不变。
- 中文：`小猫坐在垫子上`（7 个字符；第 1 章字符表没有中文，编码结果是 7 个 `<unk>`，加特殊 token 后 9 个编号）。
- 失败点：英文样例本身就是长度失败（24>16）；中文样例是覆盖失败（7 个 `<unk>`）。不再单独设长句。

2.1 在 `ch01/end` 上跑第 1 章字符基线；`ch02/end` 从 2.2 起用 BPE。中文在 2.1 全部是 `<unk>`，2.3 建好码点表之后才有真实编号；正文要把这两个阶段分开写。

### 管线随小节增长

|节|新增/换上的步骤|节末示例输出|
|---|---|---|
|2.1|第 1 章字符基线 + 手写片段合并占位|英文 24>16；中文 7 个 `<unk>`；手写合并后 13 个符号（加特殊 token 15）|
|2.2|`merge_pair`、`count_pairs`、`learn_merges`|实际得到的合并（最多 16 条）；英文/中文符号序列|
|2.3|`BPETokenizer.train`、词表顺序、特殊 token|实际词表大小；英文/中文 ids|
|2.4|`encode`、`decode`；`save`/`load` 只给文件格式|往返文本；未知字符的 `<unk>` 行为|
|2.5|`_merge_by_rank` 双向链表 + 最小堆|与朴素编码相同的 ids|
|2.6|`token_count`、`compression_ratio`、`unknown_count`、报告脚本|字符数、token 数、压缩率、OOV|
|2.7|`GPTConfig.vocab_size` + 固定 id 回归|`[T, V]` logits、argmax；回归一致|

### 2.1 的占位与删除

- 手写合并只用于 2.1 演示：`a`+`t`→`at`、`s`+`at`→`sat`、`m`+`at`→`mat`、`t`+`h`→`th`、`th`+`e`→`the`，英文样例从 22 个符号降到 13 个，加特殊 token 后是 15，进入上下文 16。它故意简单、确定、可以手算，不是算法；`cat` 和 `on` 故意保留为字符，说明手写合并是部分的。
- 2.1 是基线节，不要求读者实现新函数；`baseline.py` 的代码按“字符表与编码 → 手写合并 → 报告与上下文检查”三段直接嵌入正文，不设独立的“参考实现”块，也不做签名空壳。
- `ch02/start/` 删除第 1 章专用文件 `placeholder.py`、`scripts/show_placeholder.py`、`scripts/render_architecture.py`、`tests/test_placeholder.py`；不做兼容层。
- `CharacterTokenizer` 在 `ch02/start/` 和 `ch02/end/` 中删除；2.1 的基线在 `ch01/end` 里跑，`show_tokenizer.py --stage 1` 用 `ch02/end/src/llm101/baseline.py` 里冻结的字符表副本，只用于对比。
- `ch02/end/` 不再生成 `architecture-N.svg`；模型没变，逐节重画架构图是噪声。2.7 用简化模型栈画 `18-tokenizer-model.svg`，并注明完整架构见 1.8。

### API 与契约

- 新增 `BPETokenizer`：`train`、`vocabulary`、`vocab_size`、`unk_id`、`bos_id`、`eos_id`、`encode`、`decode`、`save`、`load`；`__init__(initial_tokens, merges, *, special_tokens=SPECIAL_TOKENS)` 负责校验并建词表。
- 三个模块级辅助函数：`merge_pair(symbols, pair)`、`count_pairs(sequences)`、`learn_merges(texts, num_merges, *, min_frequency=2)`；`Pair = tuple[str, str]`。
- 三个指标函数：`token_count(tokenizer, text)`、`compression_ratio(tokenizer, text)`、`unknown_count(tokenizer, text)`；放在 `src/llm101/tokenizer.py`，因为只依赖 tokenizer。
- 词表顺序固定：特殊 token（按 `special_tokens` 给定顺序）→ 初始码点（字典序）→ 合并结果（合并顺序）。`<unk>`/`<bos>`/`<eos>` 的 id 是 0/1/2；`bos_id`/`eos_id` 的数值从第 1 章的 66/67 变成 1/2，含义不变。
- `encode`/`decode` 的签名与关键字参数与第 1 章一致；未知码点编码成一个 `<unk>`，`decode` 默认跳过特殊 token，所以往返对未知字符有损。特殊 token 只由 `add_bos`/`add_eos` 控制。
- `save` 只写 `format_version`、`special_tokens`、`initial_tokens`、`merges` 四个字段；`load` 重建词表。不保存派生词表，避免文件与代码不一致。
- 本章不加入 `<pad>`；到真正需要补齐序列的章节再引入。

### 教学语料

- `samples/english.txt`、`samples/chinese.txt`：各 200 行，一行一句，UTF-8/LF，无空行；主题限定在动物、家庭、天气、日常动作；全部自写，随仓库文字采用 CC BY 4.0；不下载、不嵌入外部数据集原文。
- `samples/README.md` 记录行数、字符数、许可、固定示例出现次数；`samples/heldout_english.txt`、`samples/heldout_chinese.txt` 只给 2.6 评估，不参与训练。
- 固定示例 `the cat sat on the mat`、`小猫坐在垫子上` 各整行出现至少 3 次；留出句里至少有一个训练语料没有的生僻字，用于 OOV 演示。
- 目标词表 512：$V = S + A + M$，其中 $S$ 是特殊 token 数、$A$ 是初始码点数、$M$ 是合并新增的 token 数（按字符串去重后）。如果初始码点数 $A$ 太大、可用合并少于 100，补充语料或把目标调低到 $3+A+100$，并在正文记录实际值；不硬凑 512。

### 测试与验收

- `ch02/start/tests/` 三个红测试：`test_learn_merges_shrinks_symbols`（2.2）、`test_tokenizer_contract_round_trip`（2.4）、`test_vocab_size_matches_model`（2.7 验收）。失败信息含 `TODO 2.x`。
- `ch02/end/tests/`：`test_tokenizer.py`（合并、词表、编解码、保存/加载、约定）、`test_report.py`（指标与报告）、`test_samples.py`（语料格式与固定示例）、`test_linked_encode.py`（链表编码与朴素编码对照）、`test_regression.py`（固定 id logits 回归、词表一致性）、`test_structure.py`（第 1 章模型测试，保持通过）。
- 回归 golden：旧配置 `vocab_size=68`、`d_model=16`、2 层、2 头、`d_ff=32`、`max_seq_len=16`、`generator=manual_seed(7)`、手写 ids `[5, 12, 3, 9]`；从 `ch01/end` 生成 logits 存到 `tests/data/ch01-logits.json`；比较用 `atol=1e-6`、`rtol=0`。
- 验收：`ch02/end` 全绿；`ch01/end` 仍 39 passed；`show_tokenizer.py --stage 1` 到 `--stage 7` 可跑；根目录测试与 `mkdocs build --strict` 通过；`samples/README.md` 统计齐全。

### 图与资产

- 图放在 `docs/assets/ch02/`，序号 01–19；同一小节可以共用序号，语义名：`01-hand-merge`、`01-token-budget`、`02-pair-loop`、`03-merge-tree`、`04-symbols`、`05-subword-methods`、`06-vocabulary-layers`、`08-encode-decode`、`09-unknown`、`10-save-load`、`11-unicode`、`12-linked-list`、`13-linked-list-trace`、`14-automaton-trace`、`15-compression`、`16-oov`、`17-tokenizer-eval`、`18-tokenizer-model`、`19-regression`。
- 2.2、2.4、2.5、2.6 的扩展阅读各配一张；2.1、2.3、2.7 的正文图不承担扩展阅读。
- 改动 SVG 后把引用处 `?v=N` 加一；按 `docs/figures.md` 和 `llm101-figure-review` 在 1400/700/390 审核。

### 与第 1 章风格的差异（有意）

- 不逐节重画架构图：模型不变，只在 2.7 画一次简化模型栈；每节仍有机制样例图。
- 不新增额外验收节：2.1 兼作起点，2.7 兼作接入模型、验收与交接；七个小节各讲一个机制。
- 仍保留“每节一个可运行 stage、同一对固定样例、节末贴实际输出”的螺旋做法。

### 落地顺序

1. 建 `ch02/start/` 与 `ch02/end/`：复制 `ch01/end/`，删除第 1 章专用文件，换 BPE 空壳与三个红测试。
2. 写教学语料与 `samples/README.md`；跑 `test_samples.py`。
3. 2.1 正文与 `show_tokenizer.py --stage 1`；2.2 合并算法；2.3 词表；2.4 编解码与保存/加载的文件格式。
4. 2.5 双向链表与最小堆；2.6 指标与报告；2.7 模型接入、golden 回归与全章验收。
5. 同步 `docs/course/ch02/index.md`、`mkdocs.yml`、`docs/glossary.md`、`docs/variables.md`，并补 `scripts/check_snapshots.py` 与 CI 章节矩阵。

## 15. 第 2 章编排审计（概念引入时机）

按 `STYLE.md` 的“引入时机”检查第 2 章。

|概念/组件|计划位置|第一次真正用到|判断|处理|
|---|---|---|---|---|
|常见片段、符号|2.1|2.1 的占位管线|只需要说明“把片段当一个单位”|2.1 不出现 BPE、子词、码点、相邻对|
|BPE、子词、码点、相邻对、合并顺序|2.2|2.2 的合并算法|需要先有符号序列和频率|2.2 写全称、译名、来历和手算|
|词表训练、特殊 token 顺序|2.3|2.3 的 `train`|需要先有合并列表|2.2 只讲合并，不讲词表训练和 id|
|`encode`/`decode`、未知字符哨兵|2.4|2.4 的编码/解码|需要先有词表|2.3 只检查 `vocabulary`，不实现编解码|
|保存/加载|2.4|2.4 的 `save`/`load` 格式说明|需要完整 tokenizer|不放到 2.3，不作为读者实现任务|
|压缩率、OOV、序列长度|2.6|2.6 的报告|需要编码和留出句|2.4 只做往返与未知字符|
|联合词表|2.6|2.6 的中英对比|需要两种语言都能编码|2.3 只建一份词表，2.6 才比较|
|固定 id logits 回归|2.7|2.7 的测试|需要旧模型和 golden|不在 2.6 提前；不用新文本 id|
|`vocab_size` 接入模型|2.7|2.7 的前向|tokenizer 冻结后才接|2.3 只算词表大小|
|`<pad>`|推迟|真正需要 padding 的章节|本章不补齐序列|不加|
|字节级 BPE|2.2 扩展阅读|不实现|只解释与码点级的差别|不写字节级代码|
|`initial_alphabet`、`max_texts`|第 7 章|真实语料的采样训练|教学语料不需要|本章不引入|
|`CharacterTokenizer`|2.1 基线|2.1|2.2 起被替换|`ch02/end` 删除；2.1 用 `ch01/end` 与脚本冻结副本|
|模型架构图|2.7 简化模型栈|2.7|模型没变，逐节重画是噪声|不生成 `architecture-N.svg`；2.7 画 `18-tokenizer-model.svg`|

## 16. 第 3 章详细设计与螺旋编排

目标：3.1 不用手调参数开场，而是从第 2 章的随机权重出发，先把“学习 = 降低训练集平均 loss”讲清楚；3.1 只定义目标、测量固定权重，不训练、不引入导数；只在结尾把方向交给 3.2。3.2 从“怎样找方向”引入导数、梯度和链式法则，训练 toy stack 的输出层并产生共享的 `stage2`；3.3–3.8 都从 `stage2` 结尾的权重开始，每节新增结构/参数并训练 200 步（3.8 为 400 步）。3.1 给出 $(-\log p)$ 函数曲线、评估流程和 loss 对比，3.2–3.8 给出 `architecture-3.N`/`loss-3.N`。第 3 章不重画真实 `TinyGPT` 架构；stage 图是 toy stack 工作台。唯一前向数值变化是精确 GELU。

### 固定示例、数据与基线

- 英文：`the cat sat on the mat`，ids 是 `[1, 366, 185, 186, 21, 2]`。
- 中文：`小猫坐在垫子上`，ids 是 `[1, 365, 184, 207, 2]`。
- 训练链数据：7 对非冲突 next-token：`366→185`、`185→186`、`186→21`、`21→2`、`365→184`、`184→207`、`207→2`。排除 `1→366` 与 `1→365`：toy stack 只看最后一个 token，同一个输入 `1` 无法同时预测两个目标；这正说明真实模型需要上下文/注意力（第 4 章）。
- 第 2 章模型：`GPTConfig(vocab_size=512, d_model=16, n_layers=2, n_heads=2, d_ff=32, max_seq_len=16)`，seed 7，参数量 12,928；旧词表 68 的配置仍用于 5,824 参数和 `ch01-logits.json` 回归。
- 3.1 的评估（不训练）：
  - seed 7（第 2 章固定权重）：`6.247080`；
  - seed 1（另一组随机权重）：`6.226605`；
  - 均匀预测（每 token `1/512`）：`6.238325 = ln 512`。
  - 三组都在 `6.24` 附近；换随机种子只带来约 `0.02` 的抖动，不是学习。
- 3.1 的 7 对数据里，每一对只有一个输入 token；模型输出 512 个概率，只取正确目标的概率 $p$，算 $-\log p$ 后平均。3.1 不训练，也不产生 checkpoint。
- toy stack：`Embedding(512,16) → [LayerNorm(16)] → Linear(16,32) → [GELU] → Linear(32,512)`。3.2–3.4 没有 LN/GELU；3.5 插入 LN；3.6 插入 GELU。早期总参数 25,632（Embedding 8,192 + 隐藏 Linear 544 + 输出 Linear 16,896）；3.5 起 25,664（+LN 32）；GELU 无参数。

### 训练链（3.2 产生 stage2；3.3–3.8 共用）

|节|起始权重|架构变化|可训练参数|步数|保存|图|
|---|---|---|---|---|---|---|
|3.1|第 2 章初始权重|`TinyGPT`（12,928 参数）|不训练|0|—|`loss-curve-3.1`、`loss-3.1`、`architecture-3.1`（评估）|
|3.2|初始 toy stack|`Embedding → Linear(16,32) → Linear(32,512)`|只训练输出 Linear；E/W1 冻结|200|`stage2`|`architecture-3.2`、`loss-3.2`|
|3.3|`stage2`|同上|只训练输出 Linear；`Parameter` 包装|200|`stage3`|`architecture-3.3`、`loss-3.3`|
|3.4|`stage2`|同上|Embedding + 两个 Linear 全部可训练|200|`stage4`|`architecture-3.4`、`loss-3.4`|
|3.5|`stage2`|插入 `LayerNorm(16)`|Embedding + LN + 两个 Linear|200|`stage5`|`architecture-3.5`、`loss-3.5`|
|3.6|`stage2`|插入 `GELU`|同 3.5；GELU 无参数|200|`stage6`|`architecture-3.6`、`loss-3.6`|
|3.7|`stage2`|同 3.6；稳定 CE/next-token|全部可训练|200|`stage7`|`architecture-3.7`、`loss-3.7`|
|3.8|`stage2`|同 3.7；最终训练|全部可训练|400|`stage8`|`architecture-3.8`、`loss-3.8`|

- 训练协议：全批量 7 对；平均交叉熵；固定步长 0.1；3.2 的循环把梯度留在局部变量，3.3 起累加到 `Parameter.grad` 并每步 `zero_grad`；最小 SGD（`p.value -= lr * grad`）；固定 seed 7；若 0.1 发散，整体调小步长并保持各节一致。3.2–3.6 用临时的平均交叉熵（小 logits），3.7 换成 `losses.softmax_cross_entropy` 并用测试证明数值一致。
- 共享 `stage2` 基线：3.3–3.8 从同一组 `stage2` 权重开始，便于比较本节新增结构/参数；不是逐节累积续训。真正的续训在第 10 章。`train_stage.py` 保留 `--checkpoint` 参数，改成 `stageN-1` 即可逐节续训，但曲线不再与共享基线可比。
- 最小 SGD 只是 stage 检查脚手架，不进入 `optim.py`/`training.py`；优化器和训练循环仍在第 5、6 章。

### 3.1 的叙述顺序与“目标优先”

3.1 必须按下面的顺序，不能先给公式，也不能先讲导数：

1. **从第 2 章接手**：模型能前向，但权重是 seed 7 随机初始化；输出的 512 个分数没有语义。先不问“怎样改参数”，而要问“怎样判断模型变好了”。
2. **缩小任务**：只看 7 对 next-token；模型输入一个 token，输出 512 个概率；只关心正确目标的概率 $p$。解释为什么排除 `<bos>` 的两对冲突。
3. **单样例的坏程度**：先给三个要求（$p$ 越低分数越大；从 0.99 到 0.01 要有明显变化；多个样例能安全合并），再用 $-\log p$；代 $p=0.99,0.5,0.1,0.01,0.001,10^{-6}$ 得 `0.01005,0.69315,2.30259,4.60517,6.90776,13.81551`。用 $1-p$ 做反例。
4. **为什么取对数**：多个样例的概率直接相乘会下溢；$\log(p_1\cdots p_{N_t})=\sum\log p_i$，乘法变加法。取负号得到总意外程度；正式名字是交叉熵/负对数似然。
5. **平均**：$L=(1/N_t)\sum_{i=1}^{N_t}-\log p_i$，$N_t=7$。解释负号、求和、除以 $N_t$；用“7 对总 loss 7 vs 70 对总 loss 14”的例子说明平均才能比较。
6. **为什么必须是一个数**：多个分开的 loss 可能互相冲突；一个标量给出全序，训练目标必须是一个数；准确率/单样例概率/生成质量是诊断指标，不替代目标。解释“降低”是符号约定：loss 定义成坏程度；定义成正确概率则希望提高，只差一个负号。
7. **测量第 2 章**：seed 7、seed 1、均匀预测三行；三组都在 `6.24` 附近，换种子不是学习。强调这是评估，不是训练。
8. **学习的工作定义**：学习是使用数据调整参数，使训练数据上的平均 loss 变小；不规定方法。提醒训练 loss 下降不等于泛化。
9. **扩展阅读**：MSE/MAE、hinge、focal、contrastive/triplet、policy gradient；loss 是设计选择。
10. **收尾**：有了尺子，但不知道往哪边走；模型有上万个参数，不能穷举；3.2 从“只改一个参数，看 loss 往哪边变”开始，引入导数/梯度/链式法则。

3.1 不引入、不使用导数、梯度、`backward`、`Parameter` 或参数更新；只在结尾把这些问题交给 3.2。图 3.1-1 是 $-\log p$ 的函数曲线，图 3.1-2 是三组固定参数的 loss 对比（不是训练曲线），图 3.1-3 是评估流程（标注“不更新参数”）。

### API 与契约

- `next_token.py`：`NEXT_TOKEN_PAIRS` 与 `pair_tensors()`；3.1 的评估和 3.2 起的 stage 训练共用。
- `loss_report.py`：`average_loss(seed)` 构造第 2 章 `TinyGPT`，前向 7 个输入，取 `[7,1,512]` 的最后一维，用 `log_softmax` 取目标概率，返回平均 $-\log p$；`build_report()` 返回 seed 7、seed 1、均匀三行。没有 `backward`。
- `Parameter`：`value`、`grad`、`zero_grad()`、`numel()`；构造时校验张量、浮点 dtype、禁止 `requires_grad`，并 `clone()` 输入；`grad` 同形状全零；`zero_grad` 用原地 `zero_()`。
- `Parameter` 不是 `torch.nn.Parameter`，不接入 autograd；本章所有梯度手写。
- `Linear.backward(grad_output) -> grad_input`；`Embedding.backward(grad_output) -> None`；`LayerNorm.backward(grad_output) -> grad_input`；`GELU.backward(grad_output) -> grad_input`。四个 `backward` 都要求先 `forward`，形状不符报 `ValueError`，未前向报 `RuntimeError`。
- `softmax_cross_entropy(logits, targets) -> (loss, grad_logits)`：`logits` 形状 `[..., V]`，`targets` 形状 `[...]` 且 `torch.long`；返回标量平均 loss 与同形状梯度；不做 `ignore_index`。
- `gradcheck.finite_difference(tensor, function, h=1e-6)` 与 `relative_error(analytic, numeric)`：测试工具，完整提供。
- `scripts/loss_report.py`：3.1 的三行评估输出。
- `scripts/train_stage.py --stage N`：构建第 N 节 toy stack，加载 `stage2`（N≥3）或初始权重（N=2），训练、保存 `artifacts/stages/stage-N.pt` 和 `metrics-stage-N.jsonl`；3.1 不训练，调用 `--stage 1` 会提示改用 `loss_report.py`。`scripts/render_stage_figures.py --stage N` 生成对应图。
- `GELU.forward` 精确 `erf`；`GELU.backward` 用 `Φ(x)+xφ(x)`；tanh 比较公式只在测试/脚本。初始化保持 0.02；`gain` 不改名；除 GELU 外前向数值不变。

### 迁移与测试

- 迁移：`Linear.weight`/`bias`、`Embedding.weight`、`LayerNorm.gain`/`bias` 变成 `Parameter`；`forward` 用 `.value`；`model.py` 的 `TransformerBlock.parameters()`/`TinyGPT.parameters()` 返回 `Parameter`，`attention.py` 不需要改；`TinyGPT.forward` 只改 `token_embedding.weight.value.transpose(...)`。
- 3.1 没有 `stage1.py`；旧的 `stage1.py`、`metrics-stage-1.jsonl` 和 stage 1 测试已删除。`train_stage.py` 已实现 stage 2–8。
- `ch03/start/tests/test_manual_gradients.py` 三个红测试：`test_parameter_records_gradient`（3.3）、`test_linear_and_embedding_backwards_match_finite_differences`（3.4）、`test_softmax_cross_entropy_matches_hand_computation`（3.7）；失败信息含 `TODO 3.x`。
- `ch03/end/tests/`：`test_loss_report.py`（3.1 三个 loss、均匀基线、报告顺序）、`test_parameters.py`、`test_manual_gradients.py`、`test_losses.py`、`test_stage_training.py`（stage 2 训练 loss 下降、checkpoint/metrics 可复现）、`test_layers.py`、`test_structure.py`、`test_regression.py`，以及第 2 章保留的 tokenizer/链表/语料测试。
- 旧 `tests/data/ch01-logits.json` 保留；3.6 把测试改名为 `test_fixed_id_logits_with_exact_gelu`，用实测最大差设定容差，docstring 写明“唯一变化是 GELU”；不重新生成 golden。非 GELU 层前向等价用 3.3 的固定小张量测试严格比较（`atol=1e-6`）。
- 验收：3.1 的三个 loss 与脚本一致；各层 `atol`/`rtol`；GELU 输出差 <2e-3；CE 梯度与有限差分一致；stage 2–8 训练 loss 下降、3.3–3.8 从 `stage2` 开始；参数量 5,824/12,928/25,632/25,664；`ch02/end` 仍 73 passed；根目录测试与 `mkdocs build --strict` 通过。
- `artifacts/stages/` 不入库；`architecture-3.N`/`loss-3.N` 是从实际运行生成的 SVG，必须与 metrics/脚本一致。

### 图与资产

- 3.1：`loss-curve-3.1.svg`（$-\log p$ 函数曲线）、`architecture-3.1.svg`（评估流程，标注“不训练”）、`loss-3.1.svg`（seed 7/seed 1/均匀三组柱状对比，$\ln 512$ 虚线）；都不是训练曲线。
- 3.2–3.8：每节两张 stage 图：`architecture-3.N.svg`（冻结/可训练、参数量）和 `loss-3.N.svg`（第 0 步、终点、起始 checkpoint、步数）。
- 机制图：3.2 `03-scalar-model`/`02-derivative`/`02-partial-x`/`02-partial-y`/`03-tensor-matmul`/`03-tensor-embedding`/`02-gradient-slope`/`03-chain-rule`/`04-autograd-graph`；3.3 `05-parameter`；3.4 `06-linear-backward`/`07-embedding-scatter`；3.5 `08-layernorm-backward`；3.6 `12-gelu-phi-erf`/`09-gelu-tanh`/`10-gelu-exact`/`11-gelu-derivative`；3.7 `13-next-token`/`14-loss-gradient`；3.8 `16-gradient-check`。
- `architecture-3.1` 是评估流程图；3.2 起 `architecture-3.N` 是 toy stack 的 stage 图，不是 `TinyGPT` 总架构；图注写清“只看最后一个 token”“不是 `TinyGPT`”。
- 改动 SVG 后把引用处 `?v=N` 加一；按 `docs/figures.md` 和 `llm101-figure-review` 在 1400/700/390 审核。

### 与第 2 章风格的差异（有意）

- 3.1 不是“定义先行”，而是“第 2 章随机权重 → 定义变好 → 单样例坏程度 → 平均 → 标量目标 → 测量 → 学习定义”；这是本章最重要的顺序。
- 3.1 没有训练曲线，只有评估对比；3.2 起才用训练曲线把“梯度是否真的有用”显形。
- 3.3–3.8 共用 `stage2` 基线，而不是逐节累积续训；这便于比较本节新增结构/参数。真正的续训在第 10 章。
- 仍保留“每节一个可运行脚本、同一对固定样例、节末贴实际输出”的螺旋做法；3.8 没有新机制，但有一次更长训练。
- 没有 tokenizer 机制节：tokenizer 在 2.7 冻结，本章只复用；第 2 章的演示脚本与报告测试不进入 `ch03/start`，但 `baseline.py` 的固定样例常量保留。

### 落地顺序

1. 建 `ch03/start/` 与 `ch03/end/`：复制 `ch02/end/`，删除第 2 章演示脚本与报告测试，保留 `baseline.py` 固定样例常量，补 `losses.py`/`layers.py` 空壳、`gradcheck.py`、`train_stage.py`/`render_stage_figures.py` 空壳和三个红测试。
2. 3.1：`next_token.py`、`loss_report.py`、`scripts/loss_report.py`、`test_loss_report.py`；正文（loss 定义/三组评估/学习定义/扩展阅读）与 `loss-curve-3.1`/`loss-3.1`/`architecture-3.1` 图；不训练。
3. 3.2：`gradcheck.py`、stage 2 训练与 `architecture-3.2`/`loss-3.2`；删掉 stage 1 训练路径。
4. 3.3 `Parameter` 与 stage3 对照；3.4 `Linear`/`Embedding` 反向与 stage4；3.5 LayerNorm/stage5；3.6 精确 GELU/stage6；3.7 稳定 CE/stage7；3.8 最终 400 步/stage8。
5. 同步 `docs/course/ch03/index.md`、`mkdocs.yml`、`docs/glossary.md`、`docs/variables.md`；补 `scripts/check_snapshots.py` 与 CI 章节矩阵。
6. 检查 stage 图与 metrics 一致、每节起始 checkpoint 正确、3.3–3.8 都从 `stage2` 开始；不要用旧 `01-training`/`01-baseline`/`15-toy-stack` 图。

## 17. 第 3 章编排审计（概念引入时机）

按 `STYLE.md` 的“引入时机”检查第 3 章。标准：如果本节/本章的管线用不到某个概念，读者就无法判断“没有它会怎样”，应推迟到真正需要它的地方。

|概念/组件|计划位置|第一次真正用到|判断|处理|
|---|---|---|---|---|
|第 2 章随机权重、next-token、7 对数据|3.1|3.1 的开篇|模型能前向但没有语义；需要一个可比较的“变好”|3.1 先接第 2 章，再缩小到 7 对；不先给损失公式|
|概率、$-\log p$、交叉熵/负对数似然|3.1|3.1 的单样例坏程度|要先知道“概率越低惩罚越大”，公式才有动机|3.1 从三个要求推出 $-\log p$；3.7 才给稳定 softmax CE 和梯度|
|平均 loss、`N_t`|3.1|3.1 的多样例汇总|7 个分开的 loss 无法排序；平均让不同大小可比|3.1 给平均公式和“7 对 vs 70 对”的例子；3.7 再给逐位置/平均实现|
|标量目标、objective、为什么降低|3.1|3.1 的目标讨论|多指标会冲突；符号约定要先说清|3.1 用一个具体冲突例子说明全序；负号约定讲清|
|seed 7 / seed 1 / 均匀基线|3.1|3.1 的实测|要让读者看到随机权重停在 `ln 512` 附近|3.1 只评估、不训练；三组数字与图一致|
|学习的工作定义|3.1|3.1 的收尾|读者需要先知道技术服务于什么，再学 `backward`|3.1 只给“用数据调整参数使平均 loss 变小”；不规定方法|
|其他 loss（MSE/MAE/hinge/focal/contrastive/policy gradient）|3.1 扩展阅读|扩展阅读|核心管线只用交叉熵；其他 loss 只做比较|扩展阅读科普，不要求实现；术语给中英文|
|导数、偏导数、梯度|3.2|3.2 的标量例子|需要先把“朝哪边改”形式化|3.2 给极限定义、偏导数和链式法则；3.1 完全不使用|
|链式法则|3.2|3.4–3.6 的层反向|层反向必须用它；先修在后|3.2 先讲标量和张量形式，再进层|
|有限差分、中心差分、`h`、相对误差|3.2|3.4 起的每层检查|没有它就无法独立验证解析梯度|3.2 提供工具；3.8 再做全章汇总|
|自动微分、计算图|3.2 扩展阅读|不进入正文实现|生产实践需要解释，但本章手写|扩展阅读讲清；正文若再提，重新给定义|
|toy stack、`stage2`、共享基线|3.2|3.2 的 stage 训练|3.3–3.8 需要同一基线比较新增结构|3.2 从初始权重训练并保存 `stage2`；3.3–3.8 都从它开始|
|最小 SGD、步长|3.2|stage 训练曲线|要让 loss 曲线动起来，但正式优化器在第 5 章|3.2 用局部梯度，3.3 起用 `Parameter.grad`；`train_stage.py` 的 `p.value -= lr*grad` 只是脚手架；不写 SGD/AdamW 类|
|`Parameter`、梯度累加、`zero_grad`、`numel`|3.3|3.4 的 `backward`|需要先有“梯度存在哪里”再写层反向|3.2 只算标量梯度，不引入容器|
|`Linear`/`Embedding` 反向、`dX`/`dW`/`db`|3.4|3.4 的层与 stage|两种参数累加方式可以对比|同节；先 Linear 后 Embedding|
|`LayerNorm` 反向、两个修正项|3.5|3.5 的层|依赖 3.4 的上游梯度和 3.2 的链式法则|不提前到 3.4；先展示朴素失败|
|精确 GELU、`erf`、CDF/PDF|3.6|3.6 的激活|需要导数，且要处理第 1 章的 tanh 近似|3.6 第一次给精确式；tanh 只作比较|
|softmax 交叉熵、`log-sum-exp`、`N_t`|3.7|3.7 的损失|需要 logits 和 targets，且 softmax 已在 1.6 出现|3.7 复述 softmax，再给稳定版和交叉熵|
|next-token shift、逐位置 loss、PPL|3.7|3.7 的固定样例|需要 ids 和损失定义|3.7 用固定 ids 展示 shift，不提前到 3.1|
|梯度检查、常见错误|3.2/3.8|3.2 的工具与 3.8 的验收|3.2 已给工具；3.8 汇总|3.8 不引入新机制|
|绑定输出、attention/block/整模型反向|第 4 章|第 4 章|本章没有注意力反向，无法做整模型|只提一句指针；toy stack 用独立输出层|
|优化器、训练循环|第 5、6 章|第 5、6 章|本章库代码只算梯度；stage 脚本只做检查|3.8 交接；第 5、6 章正式实现|
|`<pad>`、padding mask|推迟|真正需要补齐的章节|固定序列不补齐|本章不加|
|`torch.nn.Parameter`、autograd|不采用|生产实践|本章手写；避免读者误用|3.3 明确区别；3.2 扩展阅读解释生产做法|

## 18. 第 4 章详细设计与编排审计

第 4 章目前 **4.1 已完成，4.2–4.6 仍为计划**：`docs/course/ch04/index.md` 是章节入口，`docs/course/ch04/4.1.md` 是已上线正文，`ch04/README.md` 是交接说明，`ch04/sections/4.1.md`–`4.6.md` 是逐节计划；`ch04/start/` 与 `ch04/end/` 已建立。新 agent 应先读 `ch04/README.md`，再读六节计划，继续按 4.2→4.6 补代码和正文。

章节页和逐节计划沿用第 2、3 章的教科书式结构：`docs/course/ch04/index.md` 先接手第 3 章（层反向已完成、真实模型仍只有前向），用一句话说明本章目标，明确这是机制章、不训练，验收标准是形状、数值正确性、接口契约和可复现性；然后给 `本章流程`、逐节目标、固定配置、cache 契约、图计划、验收、实现取舍和“不做什么”。每节计划按 `目标`、`内容安排`、`涉及代码`、`涉及图`、`验收`、`写作注意` 组织，目标用“能推导/能写出/能解释/能验证”的读者可检验表述；不强行编造度量或基线。

### 小节流程与每节目标

|小节|标题|本节目标与依赖|
|---|---|---|
|4.1|注意力反向：softmax 与 mask|**已完成**：由 `O = A V` 复用第 3 章矩阵乘法反向得到 `dA`/`dV`，再推 softmax 向量—雅可比 `dS` 与 mask 零梯度；**不放缩放**|
|4.2|缩放、多头与 Q/K/V 输出投影|4.1 的 `dS` 除以 `sqrt(d_head)` 得原始 `QKᵀ` 的梯度 `dR`，推出 `dQ`/`dK`；拆头/拼头、`out_proj`、Q/K/V 投影|
|4.3|缓存、形状与接口|固定 `(output, cache)`、`TinyGPT` 内部缓存、`forward_with_cache`、`[T]`/`[B,T]`；必须在 block/model 之前|
|4.4|残差与 Pre-LN 的 block 反向|两条残差、`norm1`/`norm2`、MLP up/GELU/down 的逆序反向|
|4.5|整模型反向与绑定权重|final norm、绑定输出头、token/position embedding 梯度累加、未出现 token 和 position 批次求和|
|4.6|有限差分、因果性与交接|tiny config 检查、模型级因果性、缓存错误、回归和第 5 章交接|

调整理由：4.1 和 4.2 原来都提缩放，现统一归 4.2；4.5 的 cache/接口原在 block/整模型之后，现前移到 4.3，避免写 4.4/4.5 时猜缓存契约；4.6 增加交接，和第 3 章的收尾方式一致。

符号约定：4.1 沿用第 1 章 1.6 的记号，注意力上下文输出用 `O = A V`，特征宽度保留给 `C`；`dO` 是上下文上游梯度，`dS` 是 softmax 输入（缩放并加因果 mask 后的 `scores`）的梯度。4.2 先写原始分数 `R = QKᵀ` 与 `dR = dS / sqrt(d_head)`，再写 `dQ = dR K`、`dK = dRᵀ Q`，不把缩放后的梯度命名为 `dS_scaled`。

### 固定契约

- `MultiHeadSelfAttention.forward`、`TransformerBlock.forward` 仍返回 `(output, cache)`；`TinyGPT.forward(token_ids)` 仍只返回 logits，避免破坏第 1–3 章测试。
- 新增 `TinyGPT.forward_with_cache(token_ids) -> (logits, cache)` 作为检查接口；`forward` 不返回 tuple。
- attention/block/TinyGPT 的 `forward` 保存 `self._cache`；`backward` 使用最近一次前向的缓存并在 `finally` 清空；`Linear`/`LayerNorm`/`GELU` 的单槽缓存继续生效。
- `MultiHeadSelfAttention.backward(grad_output) -> d_inputs`、`TransformerBlock.backward(grad_output) -> d_inputs`、`TinyGPT.backward(grad_logits) -> None`。
- 绑定输出：没有独立 `output` Linear；`TinyGPT` 用 `hidden @ token_embedding.weight.T`；`parameters()` 只列一次 `token_embedding.weight`，反向同时累加输出头 `dE_out` 和输入查表梯度。
- position embedding 前向按 `[T]` 查表并广播；批量反向先对 `B` 求和，再调用 `position_embedding.backward`。
- 保留 `[T]` 和 `[B,T]` 输入；`MultiHeadSelfAttention`/`TransformerBlock` 的 cache 形状随输入是否带批次维变化。

### 测试与落地

- `ch04/start` 从 `ch03/end` 复制后删除 `stage2.py`、`next_token.py`、`loss_report.py`、stage 训练/渲染/检查脚本和对应测试；保留 `Parameter`、四层反向、稳定 CE、`gradcheck.py`、tokenizer、samples、通用测试和 `tests/data/`。`attention.py`/`model.py` 的 `backward` 改为 TODO 空壳，并新增注意力、block、整模型/绑定权重三个红测试。
- `ch04/end` 只改 `attention.py`/`model.py` 和新增测试；不引入 stage/training/optimizer。正文页面写到 `docs/course/ch04/4.1.md`–`4.6.md`，每写完一节加入 `mkdocs.yml` 导航，并同步 `ch04/sections/4.N.md` 的状态、代码、图和验收数字。
- 4.1 已落地：`attention.py` 新增 `softmax_backward`、`attention_context_backward`，`test_attention_backward.py` 5 项测试通过，`show_attention_backward.py` 与 `render_attention_backward.py` 完成，图 4.1-1 生成；`ch04/end` 100 passed，`ch04/start` 95 passed / 3 failed（预期 `TODO 4.1/4.2`、`4.4`、`4.5`）。
- tiny config 推荐 `GPTConfig(vocab_size=7, d_model=4, n_layers=2, n_heads=2, d_ff=8, max_seq_len=4)`，`B=2,T=3`，`float64`，全模型 396 个参数；注意力单元测试用 `d_model=8, n_heads=2, head_dim=4`。block/整模型检查必须记录是全参数还是采样检查及实际容差。
- 验收：`ch04/end` 测试全绿；`ch03/end` 113 passed、`ch02/end` 73 passed、`ch01/end` 39 passed、根目录测试和 `uv run mkdocs build --strict` 不回归；图按 1400/700/390 审核。
- 图：第 4 章不训练，不生成 stage 图；机制图为 `01-attention-backward.svg`、`multihead-backward.svg`、`block-backward.svg`、`tied-output.svg`，可选 `cache-contract.svg`，放 `docs/assets/ch04/`。

### 概念审计

|概念/组件|首次使用|判断|
|---|---|---|
|`dA`/`dV`/softmax 向量雅可比/`dS`|4.1|需要 3.7 的 `p−onehot` 与行和性质；4.3 之前不依赖 Q/K 投影|
|缩放 `1/sqrt(d_head)`、`dQ`/`dK`|4.2|依赖 4.1 的 `dS`；4.1 不提前写|
|拆头/拼头、`out_proj`/Q/K/V 投影|4.2|第 1 章前向已定义；第 3 章 `Linear.backward` 已具备|
|`(output, cache)`、内部缓存、`TinyGPT.forward_with_cache`|4.3|block/model 反向必须先知道 cache；不能拖到 4.5|
|Pre-LN/残差、MLP up/GELU/down|4.4|前向第 1 章已有；3.5/3.6 反向已有|
|final norm、绑定输出头、输入/输出共享嵌入|4.5|先有 block 反向，再组装整模型；绑定权重必须单独测试|
|有限差分、因果性|4.6|第 3 章工具和 `ch01` 因果性测试已有；本章只汇总和升级到模型级|
|优化器/训练循环/真实语料|第 5–7 章|第 4 章只做反向，不提前实现|

## 修订记录

- 2026-12-20：简化 4.1 的 `dA`/`dV` 推导：直接复用第 3 章 3.2/3.4 的矩阵乘法反向公式，只保留 2×2 形状/转置例子和错误转置反例；同时修复手机端长行内公式导致的整页横向滚动。

- 2026-12-19：完成第 4 章 4.1：新增 `docs/course/ch04/4.1.md`、`attention.py` 的 `softmax_backward`/`attention_context_backward`、`test_attention_backward.py`、示例与图生成脚本、图 4.1-1；建立 `ch04/start`/`ch04/end` 并清理第 3 章 stage 内容；同步章节入口、小节计划、变量表、术语表、导航和状态；把 4.1 的上下文符号统一为 `O`/`dO`。

- 2026-12-19：对齐第 4 章章节页与前三章的叙事结构：补章节开头接手/目标、`本章流程`、每节目标和 `本章的实现取舍`；明确第 4 章是机制章、无 stage 图；统一 4.1/4.2 的符号为 `dS`（softmax 输入梯度）与 `dR = dS / sqrt(d_head)`；补每节 `涉及图` 与写作流程。

- 2026-12-18：补齐第 4 章交接记录：新增 `ch04/README.md`、`ch04/sections/4.1–4.6.md`、`PLAN.md` §18；调整 4.1/4.2 缩放归属，缓存/接口前移到 4.3，4.6 增加交接；明确 `TinyGPT.forward` 仍返回 logits、`forward_with_cache`、cache 生命周期和绑定输出头契约。

- 2026-11-23：建立本文件，记录快照链结构、四项工程决策与十一章清单。
- 2026-11-23：可视化改为 Python web server + 前端分离（**已废止**，见 §3.3）：服务器导入本章代码，每层一个 API，浏览器不重复计算；可视化资源只放章节目录内，`docs/` 不再复制；相应去掉 Node 对齐测试。
- 2026-11-23：第 1 章配置从 `d_model=32`/`d_ff=64`（19,840 参数）缩小到 `d_model=16`/`d_ff=32`（5,824 参数），理由是页面展示与手算核对优先；同时明确本文件只是草案，后续可调整。
- 2026-11-23：生成 `ch01/` 骨架（小节骨架 + `start` 脚手架 + `end` 占位），并新增第 10 节交接清单。
- 2026-11-26：确定术语出现顺序：专业术语不早于介绍并实现它的章（章内按小节）；第 1 章的章节总览与 1.1 按此重写。
- 2026-11-26：术语首次出现附中文译名（多种通用译法全列），无公认译名不强译；新增书末术语表 `docs/glossary.md`。
- 2026-11-26：要求每节配 SVG 结构/数据流图与输入输出例子，节末加“数学补充”；1.3 按此重写。
- 2026-11-26：第 1 章改为螺旋编排：每节用同一示例输入跑通管线，未实现组件用占位，节末给输出与架构图；详见第 12 节。
- 2026-11-26：要求文章与示例里的 Python 代码带完整类型注解；新增 `tests/test_docs_examples.py` 检查 `docs/**/*.md`。
- 2026-11-26：tensor 概念提前到 1.1，先讲“多维数组”的本质；新增“扩展阅读”讲概念动机。
- 2026-11-26：每节按“接口 → 参考实现 → 逐函数实例结果”组织，解释结果并配矩阵/多阶段图。
- 2026-11-26：全书采用教科书式风格（`STYLE.md`）：概念与函数逐个介绍，复杂实现给分步分析与图例。
- 2026-11-26：新增“概念的引入时机”规范（`STYLE.md`）与第 1 章编排审计（第 13 节）：tensor 移到 1.3、`<pad>` 删除、`Parameter` 移到第 3 章、`Linear` 移到 1.6。
- 2026-11-27：公式改用 MkDocs `pymdownx.arithmatex` + MathJax 渲染；正文一律用 `$...$`/`$$...$$`，不再用代码块或反引号写公式。
- 2026-11-27：新增全书变量表 `docs/variables.md`；短变量首次出现必须说明含义；修正“X 是 [..]”为“X 的形状是 [..]”，并区分特征维 `C` 与 `Linear` 的 `in_features`/`out_features`。
- 2026-11-27：写作规范补充“每个公式下面给最小计算范例”；1.6 展开“头/拆头/多头”和“softmax 的性质、动机、与注意力的关系”。
- 2026-11-27：规范补充“矩阵/向量/张量值和运算用数学公式，不用代码块”；1.6 的矩阵例子改为 `bmatrix`/`aligned`，1.5/1.4 的小例子同步。
- 2026-11-27：取消第 1 章的 web server、浏览器前端和逐层 trace（含 `forward_with_trace`、stage 8、`test_api.py`、`web/`）；第 1 章收为 1.1–1.9，1.9 只做验收、小结与交接，原理展示继续用 SVG 图、命令行输出和测试。
- 2026-11-27：补写作规范：新增 `docs/figures.md` 图规则入口；`STYLE.md` 增补“断言配例、先修顺序、术语来历、库函数介绍、每节两张图、公式复核、轴标签/边距”；`ch01/README.md` 增补提交与发布、指针自检、图审核；修正过期 1.10/服务器引用、39/40 测试数字、1.7 上游图角色和根 README 章节数；CI 增加 `ch01/end` 测试。
- 2026-11-27：按全书流程重排第 5–11 章为“优化器 → 小模型训练 → 真实语料/最终 tokenizer → 缩放 → 推理 → 限时训练 → 评估”；明确第 1 章 API 为基线、`final/` 第 11 章再生成、第 2 章 tokenizer 契约测试、第 3 章 GELU 精确化、第 8 章初始化/缩放、教学语料和快照校验规则；同步第 10/11 节交接与未决项。
- 2026-11-27：完成第 2 章规划：新增 `ch02/README.md`、`ch02/sections/2.1.md`–`2.6.md`（当时编号；2.5 插入后为 2.1–2.7），确定固定英中样例、2.1 手写合并占位、当时的六个 stage、BPE 契约、教学语料规格、固定 id logits 回归、当时的 17 张图的语义名与概念引入审计；新增 §14–15，更新第 2 章清单、交接清单与路线图状态。
- 2026-11-27：第 2 章 2.1 已写完：`ch02/start/` 的 BPE 空壳与 3 个红测试、`ch02/end/` 的 stage-1 基线演示与图 2.1-2；固定样例改为同义平行对：英文 `the cat sat on the mat`、中文 `小猫坐在垫子上`；英文样例本身承担 24>16 的长度反例，不再单独设长句；2.1 的手写合并改为 `a+t`、`s+at`、`m+at`、`t+h`、`th+e` 五步，22 个符号降到 13 个，加特殊 token 后 15。

- 2026-11-27：为 2.1 增加手写合并工作示意图（图 2.1-1，22→19→18→17→13）；原 token 预算图改为图 2.1-2。

- 2026-11-27：2.2 已写完：`merge_pair`、`count_pairs`、`learn_merges`，stage 2、7 项合并测试与 4 张图；2.3 起建立教学语料和词表。
- 2026-11-27：2.2 评审修正：字节级 BPE 的首次介绍改为 2.2 扩展阅读，并同步术语表、章节 README 与正文的固定样例说明。

- 2026-11-27：2.3 已写完：教学语料 `samples/`（400 行、12,709 字符、143 码点）、`BPETokenizer.train` 与 512 词表、stage 3、词表层图与增长图；2.4 起实现编解码。

- 2026-11-27：删除 2.3 的词表增长图（原图 2.3-2）；该图对理解词表训练算法没有额外作用，保留下来的 2.3-1 已说明 3+143+366。

- 2026-11-27：2.4 已写完：`encode`/`decode`/`save`/`load`、哨兵与未知字符、stage 4、8 项测试与 4 张图；`ch02/end` 55 passed。

- 2026-11-27：原 2.5（现 2.6）已写完：指标函数、`ReportRow`/`build_report`、当时的 stage 5、`tokenizer_report.py`、3 张图；`ch02/end` 当时 61 passed。

- 2026-11-27：原 2.6（现 2.7）已写完：当时的 stage 6、参数量 12,928、固定 id 回归与 2 张图；`ch02/end` 当时 67 passed，第 2 章小节完成。

- 2026-11-28：插入新 2.5“加速 encode：双向链表与最小堆”；原 2.5 评估顺移为 2.6，原 2.6 模型接入顺移为 2.7。新增 `encode_naive` 对照、`test_linked_encode.py`、`12-linked-list.svg`，并把原堆/自动机示意图改为 13/14、原 12–16 顺移为 15–19；stage 5/6/7 顺移。

- 2026-11-28：确定 tokenizer 预切分方案：不做英文词级分词/词干化；第 7 章 7.4–7.5 做 A/B/C，其中 A/B 是码点级预切分对比，C 是字节级参照；默认采用码点级 BPE + 轻量预切分，按分语言压缩率、覆盖率/OOV、序列长度决定，正式下游 PPL 留给第 10/11 章，并记录选择理由。
- 2026-11-28：完成第 3 章规划：新增 `ch03/README.md`、`ch03/sections/3.1.md`–`3.8.md`、§16–17、本章 16 张图的语义名与概念审计；把旧六节重排为“3.1 起点 → 3.2 梯度/链式/有限差分 → 3.3 Parameter → 3.4 Linear/Embedding → 3.5 LayerNorm → 3.6 精确 GELU → 3.7 损失/next-token/toy stack → 3.8 验收与交接”。理由：有限差分必须先于所有层反向出现；起点/收尾节与第 1、2 章一致；`Parameter` 生命周期与导数分开；`Linear`/`Embedding` 合并对比参数累加。旧 golden 保留，3.6 只改容差并写明唯一变化是 GELU；`numel()`、`gain` 命名和 0.02 初始化保持第 1 章 API；本章不实现注意力/block/整模型反向。
- 2026-11-28：按“先讲训练、再讲技术”调整 3.1：标题改为“训练是什么，以及本章交付什么”；先给训练的工作定义、本质、单参数例子（`L(w)=(w-3)^2`，3 步到 `w=2.976`）和产出物（参数/检查点），再讲第 2 章前向与单权重扰动。新增图 `01-training.svg`，本章 16→17 张；同步 `ch03/README.md`、`docs/course/ch03/index.md`、§5/§16/§17 与路线图。（此版已被下一条“问题优先 + 逐节训练”取代。）
- 2026-11-28：按“问题优先 + 逐节训练”重做第 3 章主线：3.1 改为“手调两参数模型 → A 成功 → 同一套参数 B 失败 → 交叉熵/平均损失 → 训练 50 步曲线 → 训练是什么/产出物/全流程 → toy stack/训练链”；3.2 产生 `stage2`，3.3–3.8 都从 `stage2` 开始，每节固定 `architecture-3.N`/`loss-3.N`，新增 `train_stage.py`/`render_stage_figures.py`。toy stack 改为渐进结构 `Embedding → [LayerNorm] → Linear(16,32) → [GELU] → Linear(32,512)`（25,632/25,664 参数）；训练数据为 7 对非冲突 next-token，最小 SGD 只作 stage 脚手架。图改为 16 张 stage 图 + 14 张机制图（约 30 张）。同步 README、章节总览、§5/§10/§16/§17 与路线图。
- 2026-11-29：第 3 章 3.1 已写完并落地：`ch03/start/` 脚手架与 3 个红测试、`ch03/end/` 的两参数 stage 1（64 passed）、`docs/course/ch03/3.1.md`、`architecture-3.1`/`loss-3.1` 图、术语表与变量表补充；验证了 A 成功/B 失败、平均损失 2.5067→0.2431 的折中。3.2–3.8 仍待写。
- 2026-11-29：第 3 章 3.2 已写完并落地：`stage2.py`、`show_gradients.py`/`train_stage.py --stage 2`、`architecture-3.2`/`loss-3.2` 和三张机制图；200 步 loss `6.238472→3.250809`，保存 `stage2.pt`（25,632 总参数、16,896 可训练、8,736 冻结）；`ch03/end` 74 passed。3.3–3.8 仍待写。
- 2026-11-30：按用户反馈重想 3.1 的导入：放弃“手调 A/B”结构，改为“第 2 章随机权重 → 定义变好 → 单样例 −log p → 平均 loss → 标量目标 → 三组评估 → 学习定义”，3.1 不训练、不出现导数；3.2 从找方向进入导数并产生 `stage2`。删除 `stage1.py`、stage 1 训练/metrics 与旧 3.1 图，新增 `next_token.py`、`loss_report.py`、`scripts/loss_report.py`、`test_loss_report.py` 和新的评估图；`ch03/end` 72 passed。同步 §5/§16/§17、README、章节总览与图注。

- 2026-12-02：第 3 章 3.3 已写完并落地：`Parameter`（`value`/`grad`/`zero_grad`/`numel`）、`Linear`/`Embedding`/`LayerNorm` 字段迁移、`show_gradients.py --stage 3`、`train_stage.py --stage 3`、`architecture-3.3`/`loss-3.3`/`05-parameter`；从 `stage2` 的 `3.250809` 继续训练 200 步到 `2.236750`，`ch03/end` 82 passed；正文与术语表/变量表已同步，3.4–3.8 仍待写。

- 2026-12-02：第 3 章 3.4 已写完并落地：`Linear.backward`/`Embedding.backward`、批次展平、重复 id 的 `index_add_`、stage4 全参数训练（25,632 可训练，`3.250809→1.857451`）、`architecture-3.4`/`loss-3.4`/`06-linear-backward`/`07-embedding-scatter`；`ch03/end` 90 passed；3.5–3.8 仍待写。

- 2026-12-03：第 3 章 3.5 已写完并落地：`LayerNorm.backward`、均值/方差修正、naive 失败与 stage5 插入 LN 全参数训练（25,664，`3.246594→0.003913`）、`architecture-3.5`/`loss-3.5`/`08-layernorm-backward`；`ch03/end` 97 passed；3.6–3.8 仍待写。

- 2026-12-04：新增番外“数学基础”大章（`docs/math/`），放在术语表之前；A 章覆盖标量/向量/矩阵/张量、形状、转置、加法/数乘、逐元素乘法/广播、矩阵乘法、单位矩阵、reshape/展平、归约、索引与 scatter-add；B 章覆盖导数、求导规则、偏导数/梯度、微分、链式法则、矩阵/张量梯度记号、有限差分和常见错误；索引说明后续可继续追加数学小节。

- 2026-12-12：第 3 章 3.6 已写完并落地：精确 `erf` GELU 与反向、tanh 对照（最大差 `4.123e-04`）、stage6 插入 LN+GELU 全参数训练（25,664，`3.248696→0.007758`）、`architecture-3.6`/`loss-3.6`/`12-gelu-phi-erf`/`09-gelu-tanh`/`10-gelu-exact`/`11-gelu-derivative`；`ch03/end` 102 passed；3.7–3.8 仍待写。

- 2026-12-13：第 3 章 3.7 已写完并落地：稳定 softmax、交叉熵/`p-onehot` 梯度、next-token shift、PPL、stage7 稳定 CE 训练（25,664，`3.248696→0.007757`）、`architecture-3.7`/`loss-3.7`/`13-next-token`/`14-loss-gradient`；`ch03/end` 111 passed。
- 2026-12-13：第 3 章 3.8 已完成：整链抽样梯度最大相对误差 `5.105e-06`；stage8 从 `3.248696` 训练 400 步到 `0.002399`；`architecture-3.8`/`loss-3.8`/`16-gradient-check`；`ch03/end` 113 passed；第 3 章收尾，下一章注意力反向。
