# 第 7 章 真实语料与最终 tokenizer

> 状态：大纲（待写）。本章小节页面随写作上线。

第 1 章使用 68 个字符的字符表，第 2 章起使用自写英中教学语料和 512 词表。这一章把数据换成真实故事语料，并在真实分布上确定最终 tokenizer。重点不是“再训练一个更大的 BPE”，而是回答三个工程问题：数据怎样可复现地进入训练；BPE 之前要不要预切分；怎样把选定的 tokenizer 变成可随机采样的 int32 token 流。

## 本章目标

- 接入英文 TinyStories 和中文 TinyStoriesZh，固定修订号与 SHA-256。
- 完成下载、校验、切分、去重/过滤、故事边界和语言配比观察（不做下采样）。
- 用完整训练切分统计初始字符表，用固定 seed 的 reservoir（蓄水池抽样）样本学习合并，训练联合 BPE 词表（固定 8192 预算）；比较 A/B 预切分方案，并把字节级 BPE 作为单独参照。
- 把故事编码成 int32 token 流，提供可随机采样的 `TokenStream`。
- 记录实验清单（manifest，机器可读的 JSON 记录）、token 数、词表尺寸和语言覆盖，保证实验可复现。
- 讨论数据许可：代码、语料和权重的再发布边界不同。

## 前置与交接

- 前置：第 6 章；需要 tokenizer、训练循环和 perplexity。
- 数据：`data/raw/` 的 TinyStories 英中语料；原始数据不进入 Git。
- 交接：`ch07/end` 是第 8 章起点；此时最终词表和 token 流已经确定，第 8 章只改模型尺寸，不再换 tokenizer。

## 本章要决定什么

第 2 章的码点级 BPE 是教学基线。第 7 章在真实语料上比较 A/B/C，不直接照搬大模型配置；A/B 是预切分（pre-tokenization）实验，C 只作字节级参照：

- **A（第 2 章基线）**：码点级 BPE，无预切分；空格是普通码点，可能跨空格合并。
- **B（推荐默认）**：码点级 BPE + 轻量预切分（pre-tokenization，在 BPE 之前把文本切成块）：先按“字母/数字、标点、空白”三类分块；除文本末尾或全是空白外，空白块并入后一个块，所以块可以以空格开头；所有块按原顺序拼接必须等于原文。例如 `" the cat "` 切成 `[" the", " cat", " "]`。块边界不可跨越；块内允许前导空白参与合并。也就是说，`" the"` 这个块可以整体成为 token，但空格不能和相邻块的字符合并。中文连续汉字是一个字母块，再在块内 BPE。
- **C（行业参考/备选）**：字节级 BPE（byte-level BPE）+ 预切分；作为单独参照，不默认采用。字节级天然覆盖任意 UTF-8，OOV 为 0，因此不与 A/B 的覆盖率/OOV 直接同表比较；8192 词表对中文字节级可能偏小；C 只在 7.5 的 8192 预算下评估，若不如 A/B 就拒绝，不把词表变更留到第 8 章。

预切分只切“块边界”，不是英文词级分词；不做词干化/lemmatization，也不引入 jieba/spaCy 式分词。训练和编码必须使用同一预切分规则；块是无损划分，所以 `decode` 按 token 字符串拼接后能还原原文，不需要另存块边界。中文没有空格，B 对连续汉字文本的合并边界与 A 基本相同；标点边界和英文前导空格会不同，必须用分语言指标观察。

选择依据是固定 token 预算下的压缩率、fertility（切分率）、覆盖率/OOV（未登录词，out-of-vocabulary）、序列长度和实现复杂度，并按英文/中文分开报告。正式的下游 loss/PPL 留给第 10/11 章，不在本章用临时训练替代。默认采用 B；若 A 的指标更好则保留 A；C 单独列为字节级参照，只有 7.5 在 8192 下数据支持时才进入最终方案；否则拒绝 C，第 8 章仍使用 8192。比较结果写入 `data/processed/tokenizers/comparison.json`，最终 tokenizer 的路径、SHA-256、选择理由和指标写入 tokenizer manifest。

## 本章结构

|小节|标题|这一节做什么|
|---|---|---|
|7.1|数据源、修订号与许可|TinyStories 英中来源；固定 revision；许可与再发布边界|
|7.2|下载、校验与目录布局|下载脚本；SHA-256；`data/raw/` 与 `data/processed/` 的分工|
|7.3|切分、清洗与故事边界|英文 train/valid；中文归档哈希切分；去重/过滤；`BOS`/`EOS`；观察而不强制调整语言配比|
|7.4|预切分与 tokenizer 实验设计|块规则与无损拼接测试；A/B 两种码点级配置 + C 字节级参照；固定 token 预算、分语言指标和比较产物；不训练任何候选词表|
|7.5|训练联合 BPE 8192 与最终选择|reservoir（蓄水池抽样，512 篇/语言）样本、完整初始字符表、合并训练；A/B 对比、C 参照；由 `compare_tokenizers.py` 写出 `comparison.json`；选定并保存 tokenizer 与 tokenizer manifest|
|7.6|Token 流与随机窗口|int32 编码；mmap `TokenStream`；随机窗口跨故事；语言覆盖计数|
|7.7|Manifest、复现与小样本验收|校验 tokenizer manifest 与 comparison；生成 `data/processed/experiment_manifest.json`；token/故事/词表统计；CI 小样本与抽样解码|

7.4 只定义规则和比较方案，7.5 才训练 8192 词表并做最终选择；这样“预切分是否值得”能在同一语料、同一 token 预算下回答，而不是先训练再补解释。

## 数据流

```text
raw 英中语料
  → 校验/切分/清洗
  → tokenizer 训练样本（reservoir）
  → 7.4 预切分策略 A/B/C + 无损拼接
  → 7.5 联合 BPE 8192 + A/B 指标比较（C 单列）
  → 最终 tokenizer + comparison.json + tokenizer manifest
  → int32 TokenStream（7.6）
  → experiment manifest（7.7）
```

## 涉及代码

```text
ch07/
├── start/
│   ├── src/llm101/corpus.py       # 数据管道空壳
│   └── scripts/                   # download/prepare 空壳
└── end/
    ├── src/llm101/corpus.py
    ├── src/llm101/tokenizer.py    # 轻量预切分、A/B/C 配置与最终 tokenizer
    ├── src/llm101/training.py     # TokenStream
    ├── scripts/download_datasets.py
    ├── scripts/prepare_training_data.py
    ├── scripts/compare_tokenizers.py
    └── tests/
```

- 新增：`corpus.py`、下载/预处理脚本、`tokenizer.py` 的轻量预切分与 A/B/C 入口、`scripts/compare_tokenizers.py`、`TokenStream`。
- 复用：第 2 章的 BPE 训练/编码/解码；`BPETokenizer.train` 增加可选的 `initial_alphabet` 与 `max_texts`（合并训练样本上限），五个公开接口不变。
- 不新增：最终模型尺寸、训练脚本、checkpoint。

## 本章验收

- `cd ch07/end && uv run pytest -q` 全绿。
- tokenizer manifest 与 experiment manifest 可复现；token 数、词表尺寸、故事数和语言覆盖被记录。
- 抽样解码回原始故事；中英文都能编码/解码。
- 块规则满足 `"".join(chunks) == text`，训练和编码使用同一分块器。
- `TokenStream` 的批次形状、随机窗口和语言覆盖计数正确。
- `data/processed/tokenizers/comparison.json` 包含每个方案（A/B/C）的字符表/合并数、分语言压缩率/fertility/序列长度、A/B 覆盖率/OOV；C 的 OOV/覆盖率标为不适用。
- `data/processed/tokenizers/tokenizer_manifest.json` 记录路径、SHA-256、最终方案、选择理由和指标；8192 词表固定，若无法达到则失败而不是在第 8 章改配置。
- 数据许可与“原始数据不进 Git”的边界写清楚。

## 本章不做什么

- 不跑正式语言模型训练或调参（第 10 章）；下游 loss/PPL 留给第 10/11 章。
- 不放大模型（第 8 章）。
- 不发布原始语料或权重；许可结论明确前只保留本地数据。
- 不做英文词级分词、词干化或 jieba/spaCy 式分词；预切分只做轻量块边界。
- 不在第 2 章引入预切分；第 2 章保持无预切分的教学基线。
