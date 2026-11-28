# 第 2 章进度：2.1–2.7 完成

## 本节新增了什么

- `src/llm101/baseline.py`：冻结的第 1 章 68 符号字符表、`character_encode`、`character_decode`、`hand_merge`、`build_report` 和 `context_error`。
- `scripts/show_tokenizer.py`：stage 1–7 的命令行输出，打印英文/中文基线、合并结果、512 词表、编解码与保存/加载、评估指标、模型前向与回归。
- `tests/test_show_tokenizer.py`：9 项测试，检查 stage 1–7 的基线、合并、512 词表、编解码/保存加载、评估指标和模型前向。
- `docs/assets/ch02/01-hand-merge.svg`：图 2.1-1，手写合并的工作过程。
- `docs/assets/ch02/01-token-budget.svg`：图 2.1-2，字符级编号与上下文 16 的对比。
- 2.2 新增 `merge_pair`、`count_pairs`、`learn_merges`，以及 `--stage 2` 和 4 张 2.2 图。
- 2.3 新增 `samples/` 教学语料、`BPETokenizer.__init__`/`train`/只读属性、`--stage 3`、`tests/test_samples.py` 与图 2.3-1。
- 2.4 新增 `encode`/`decode`，以及作为只读文件格式参考的 `save`/`load`；另加 `--stage 4`、8 项 tokenizer 测试与 4 张 2.4 图。
- 2.5 新增双向链表编码 `_merge_by_rank`、`_SymbolNode`、`_push_candidate`、仅作对照的 `encode_naive` 与 `--stage 5`；另加 5 项 `test_linked_encode.py` 和 3 张 2.5 图。
- 2.6 新增 `token_count`、`compression_ratio`、`unknown_count`、`ReportRow`、`build_report` 与 `scripts/tokenizer_report.py`；另加 `--stage 6`、5 项 `test_report.py` 测试与 3 张 2.6 图。
- 2.7 新增 `--stage 7`、`tests/test_regression.py` 的 5 项回归/一致性测试、`tests/data/ch01-logits.json` 基准与 2 张 2.7 图；`model.py` 未改。

`src/llm101/tokenizer.py` 已经是完整 tokenizer；`tests/test_tokenizer.py` 23 passed，`tests/test_show_tokenizer.py` 9 passed，`tests/test_linked_encode.py` 5 passed，`tests/test_report.py` 5 passed，`tests/test_regression.py` 5 passed，`tests/test_samples.py` 3 passed，整章 `ch02/end` 73 passed。

## 怎么验证

```bash
cd ch02/end
uv sync --extra dev
uv run python scripts/show_tokenizer.py --stage 1
uv run python scripts/show_tokenizer.py --stage 2
uv run python scripts/show_tokenizer.py --stage 3
uv run python scripts/show_tokenizer.py --stage 4
uv run python scripts/show_tokenizer.py --stage 5
uv run python scripts/show_tokenizer.py --stage 6
uv run python scripts/show_tokenizer.py --stage 7
uv run python scripts/tokenizer_report.py
uv run pytest tests/test_show_tokenizer.py -q
uv run pytest tests/test_linked_encode.py -q
uv run pytest tests/test_tokenizer.py -q
uv run pytest tests/test_report.py -q
uv run pytest tests/test_regression.py -q
uv run pytest tests/test_samples.py -q
```

预期：

- 英文 `the cat sat on the mat`：22 个字符、24 个编号，`model` 行是 `ValueError: sequence length 24 exceeds the model context of 16`。
- 中文 `小猫坐在垫子上`：7 个字符、9 个编号，其中 7 个 `<unk>`，`decoded` 是空字符串。
- 手写合并：英文 13 个符号，加 `<bos>`/`<eos>` 是 15。
- stage 4：英文 6 个 id、中文 5 个 id，`round trip` 为 `True`；`猫🦊` 是 4 个 id，默认解码为 `猫`；保存/加载后 `same encode` 为 `True`。
- stage 7：词表 512、参数 12,928；每条样例在 ids 后输出 `tokens`，例如英文 `['the cat sat ', 'on the ', 'ma', 't']`、中文 `['小猫', '坐在', '垫子上']`，`reload match` 为 `True`。
- `tests/test_show_tokenizer.py`：9 passed。
- `uv run python scripts/tokenizer_report.py`：输出 512/143/366 和六行报告；英文样例 5.50、中文样例 2.33，留出句 1.50–3.90，3 个 `<unk>`。
- `uv run pytest tests/test_tokenizer.py -q`：23 passed。
- `uv run pytest tests/test_samples.py -q`：3 passed。
- `uv run pytest tests/test_linked_encode.py -q`：5 passed。
- `uv run pytest tests/test_report.py -q`：5 passed。
- `uv run pytest tests/test_regression.py -q`：5 passed。

2.7 完成时，`ch02/end` 的测试全部通过。

## 下一节入口

第 2 章完成。第 3 章从 `ch02/end` 继续：给权重加 `Parameter`，补 `Linear`、`Embedding`、`LayerNorm`、`GELU` 的 `backward`（注意力、block 和整模型的反向在第 4 章），加 softmax/交叉熵和 next-token 目标；tokenizer 与 `samples/` 冻结。

## 回归基准

`tests/data/ch01-logits.json` 由冻结的 `ch01/end` 生成：旧配置 `vocab_size=68`、seed 7、手写 ids `[5, 12, 3, 9]`，形状 `[1, 4, 68]`。测试用 `atol=1e-6`、`rtol=0` 比较；文件里的 `generated_with` 记录生成时的 Python/torch 版本。不要用 `final/` 或新模型重新生成。
