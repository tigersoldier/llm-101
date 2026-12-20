# 第 4 章进度：4.1 完成（4.2–4.6 待写）

## 本节新增了什么

- 4.1：`src/llm101/attention.py` 的 `softmax_backward` 与 `attention_context_backward`，实现 `dA = dO Vᵀ`、`dV = Aᵀ dO` 和 `dS = A ⊙ (dA − rowsum(dA ⊙ A))`；前向 `MultiHeadSelfAttention.forward` 保持不变。
- `tests/test_attention_backward.py`：5 项测试，覆盖 `dA/dV/dS` 的 float64 中心差分、因果 mask 严格上三角零梯度、softmax 行和为零、无批次 `[H,T,D]` 形状和形状错误校验。
- `scripts/show_attention_backward.py`：打印固定样例 `A[0,0]`、手算行 `t=1`、中心差分最大相对误差和 mask/row-sum 检查。
- `scripts/render_attention_backward.py`：生成 `docs/assets/ch04/01-attention-backward.svg`（图 4.1-1）。
- `docs/course/ch04/4.1.md`：正文；同时更新 `mkdocs.yml` 导航、`docs/glossary.md`、`docs/variables.md`、`docs/course/ch04/index.md`、`docs/course/roadmap.md` 和根 `README.md`。
- 从 `ch03/end` 复制并裁剪了 `start/` 与 `end/`：保留 tokenizer、`samples/`、`baseline.py`、`Parameter`、层反向、稳定 CE 和 `gradcheck.py`；删除 `stage2.py`、stage 训练/渲染/检查脚本、stage 测试和 toy-stack 测试。

`ch04/start` 是本章起点脚手架：保留 3 个红测试（`TODO 4.1/4.2`、`TODO 4.4`、`TODO 4.5`），当前 95 passed / 3 failed。`ch04/end` 当前 100 passed。

## 怎么验证

```bash
cd ch04/end
uv sync --extra dev
uv run python scripts/show_attention_backward.py
uv run python scripts/render_attention_backward.py
uv run pytest -q
```

预期：

- `show_attention_backward.py` 打印 `A[0,0]` 的 3×3 权重（每行和为 1，严格上三角为 0）、`dA[0,0,1]=[0.0591, -0.2300, 0.0297]`、`dS[0,0,1]=[0.0723, -0.0723, 0.0000]`、`dV[0,0,2]=[0.0000, 0.0000, 0.0000, 0.0000]`。
- 中心差分最大相对误差：`dA` `4.064e-08`、`dV` `2.190e-10`、`dS` `1.725e-08`；mask 位置 `dS` 最大绝对值 `0.000e+00`；softmax 反向行和最大绝对值 `2.359e-16`。
- `ch04/end` 当前 `100 passed`；`ch04/start` 仍是 `95 passed / 3 failed`（预期 3 个 `TODO` 红测试）。
- 图 4.1-1 按 1400/700/390 审核通过；页面通过 `mkdocs build --strict`。

## 下一节入口

4.1 已经提供了从 `O = A V` 到 softmax 输入的反向 helper。4.2 继续补齐缩放、`dQ`/`dK`、拆头/拼头、`out_proj` 和 Q/K/V 投影，并把它们接入 `MultiHeadSelfAttention.backward`；4.3 固定 cache 和 `forward_with_cache` 的接口；4.4 做 block 残差/Pre-LN；4.5 做整模型与绑定输出头；4.6 做全章验收。

## 回归基准

- `ch03/end`：113 passed；`ch02/end`：73 passed；`ch01/end`：39 passed。
- 根目录测试与 `uv run mkdocs build --strict` 不回归。
