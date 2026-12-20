# LLM 101：从零训练一个小语言模型

这是一个面向会 Python 的读者的手把手课程：从公开短故事语料出发，逐步实现 tokenizer、decoder-only Transformer、预训练与推理，最终得到一个能续写短句的小模型。

在线阅读：<https://tigersoldier.github.io/llm-101/>

## 教学目标

- 用 PyTorch 张量和矩阵运算，但不依赖 autograd；手写有代表性的反向传播与参数更新。
- 以清晰、可读、CPU 可运行优先，不以性能优化为目标。
- 只训练一个中英混合模型；语料不加入语言控制标记，靠提示文本区分语言。
- 用验证集 loss/perplexity 和固定提示词生成结果评估；按时长实验选出最短达标版本。
- 教程内容使用中文，代码和练习在本地运行；网站由 MkDocs 生成，部署在 GitHub Pages。

## 当前状态

已实现教学版 Unicode-codepoint BPE tokenizer、手写梯度与 SGD/AdamW、因果多头自注意力、Pre-LN decoder-only Transformer，以及完整语料预处理、显式梯度训练、验证、断点续训和自回归生成脚本。有限差分测试覆盖了注意力与小型完整模型的参数梯度。课程只训练一个中英混合模型，已完成 5 小时基线和 1/3/5 小时累计对照，结果见[实验结果](docs/course/results.md)；模型权重再发布许可复核仍待完成。

## 本地开发

```bash
uv sync --extra dev --extra docs
uv run pytest
uv run ruff check src tests scripts
uv run pyright --project pyrightconfig.json
uv run mkdocs serve
```

## 数据准备与训练

首次运行需要下载约 2.4 GB 原始语料，再生成本地 token 流：

```bash
uv run python scripts/download_datasets.py
uv run python scripts/prepare_training_data.py
uv run python scripts/train_model.py --hours 5
```

课程只训练中英混合模型：联合词表、完整两边训练切分、不加语言控制 token。训练默认 CPU、批次大小（batch size）4、上下文 128、AdamW 学习率 `3e-4`，每 5 分钟记录验证指标并保存断点。将实验延长到 12 小时可在原运行目录加 `--resume`；具体评估流程见[实验方案](docs/course/experiment-protocol.md)。生成示例：

```bash
uv run python scripts/generate.py \
  --model artifacts/runs/bilingual-5h-seed20261027/model-5h.pt \
  --tokenizer data/processed/tokenizers/bilingual.json \
  --prompt "小兔子走进了"
```

原始数据、token 流和训练检查点都留在本地，不提交到 Git。

## 目录约定

- `PLAN.md`：章节重构计划（快照链结构、已定决策、章节清单、交接清单），不随单元测试变更。
- `ch01/`、`ch02/`：第 1、2 章已完成——`ch01/` 有 9 个小节（`end/` 39 passed），`ch02/` 有 7 个小节（`end/` 73 passed）；`ch03/` 的 3.1–3.8 已完成（`start/` 脚手架、`end/` 的 3.1 评估、stage 2–8、正文与图；`end/` 113 passed）；第 4 章的 4.1 已完成（`ch04/` 有 `start/` 脚手架、`end/` 的注意力反向 helper、正文与图；4.2–4.6 待写）。后续章节建 `ch05/` … `ch11/`。
- `final/`：课程完成时的完整代码快照，包含 `src/`、`scripts/`、`tests/`、依赖锁定文件和生成样例，可脱离主仓库独立 `uv sync` 与运行。后续每章也会有同样形式的章节目录，保存该章结束时的代码。
- `docs/`：中文课程和数据来源说明。
- `src/llm101/`：逐步构建的可复用 Python 实现。
- `tests/`：单元测试、数值梯度检查和训练/推理回归测试。
- `data/raw/`、`data/processed/`：本地数据，忽略提交到 Git。
- `artifacts/`：本地检查点；最终选定的权重计划作为 GitHub Release 附件发布，不放进 Git 历史。

训练语料的上游许可证与模型权重许可分开记录。发布数据或权重前会复核来源、署名和许可条件。
