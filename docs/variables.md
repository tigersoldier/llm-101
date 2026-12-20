# 变量表

本书的短变量分两类：**形状/数学符号**（$T$、$C$、$B$ 等）和**代码参数名**（`in_features`、`out_features` 等）。同一个量在不同层可能有多个名字；这张表给出对照，正文每节第一次用到短变量时也会再提醒一次。表中的“当前取值”指第 1 章；后续章节的取值随章变化（例如第 8 章 $C=256$、词表 8192），会在各章页面和本表补充。

## 形状与短变量

|符号|含义|当前取值（第 1 章）|代码名|首次出现|
|---|---|---|---|---|
|$T$|序列长度，也就是位置数|13|`token_ids.shape[-1]`|[1.3](course/ch01/1.3.md)|
|$C$|每个位置的宽度，也就是特征维|16|`d_model`、`WIDTH`|[1.3](course/ch01/1.3.md)|
|$B$|批次大小，同时处理的序列条数|1、2、4|张量第 0 维|[1.4](course/ch01/1.4.md)|
|$H$|注意力头数|2|`n_heads`|[1.6](course/ch01/1.6.md)|
|$D$|每个头的宽度，`D = C / H`|8|`head_dim`|[1.6](course/ch01/1.6.md)|
|`vocab`|词表大小|68|`vocab_size`、`VOCAB_SIZE`|[1.2](course/ch01/1.2.md)|
|`max_seq_len`|上下文长度，位置表行数|16|`GPTConfig.max_seq_len`|[1.4](course/ch01/1.4.md)|
|`n_layers`|TransformerBlock 的层数|2|`GPTConfig.n_layers`|[1.8](course/ch01/1.8.md)|
|$d_{\text{ff}}$|MLP 隐藏层宽度|32|`d_ff`|[1.7](course/ch01/1.7.md)|

## 层与张量

|符号|含义|形状|首次出现|
|---|---|---|---|
|$X$|`Linear` 的输入|`[..., in_features]`|[1.6](course/ch01/1.6.md)|
|$W$|`Linear` 的权重|`[in_features, out_features]`|[1.6](course/ch01/1.6.md)|
|$b$|`Linear` 的偏置|`[out_features]`|[1.6](course/ch01/1.6.md)|
|$Y$|`Linear` 的输出|`[..., out_features]`|[1.6](course/ch01/1.6.md)|
|$o$|1.3 的输出向量|`[C]`|[1.3](course/ch01/1.3.md)|
|$W_{\text{out}}$|1.3 的固定输出矩阵|`[C, vocab]`|[1.3](course/ch01/1.3.md)|
|$E$|词嵌入表 / token embedding table（代码里叫 `token_embedding.weight`）|`[vocab, C]`|[1.3](course/ch01/1.3.md)|
|$P$|位置嵌入表 / position embedding table（代码里叫 `position_embedding.weight`）|`[max_seq_len, C]`|[1.4](course/ch01/1.4.md)|
|$scores$|1.3 的 68 个分数|`[vocab]`|[1.3](course/ch01/1.3.md)|
|$Q$、$K$、$V$|注意力的查询/键/值|`[T, C]`|[1.6](course/ch01/1.6.md)|
|$h_t$|位置 $t$ 的 token + 位置向量|`[C]`|[1.4](course/ch01/1.4.md)|
|$Z$|最终隐藏状态，也就是最终 LayerNorm 的输出（代码里叫 `hidden`）|`[B, T, C]`|[1.8](course/ch01/1.8.md)|
|`logits`|模型最后输出的词表分数|`[B, T, vocab]`|[1.8](course/ch01/1.8.md)|

## $C$ 与 `in_features` 不是同一件事

$C$ 是**特征维**：一个位置的向量有多少个数字，本章是 16，代码里叫 `d_model` 或 `WIDTH`。

`in_features` / `out_features` 是 **`Linear` 自己的输入/输出宽度**，不是新的特征维：

- Q/K/V 投影用 `Linear(C, C)`，所以 `in_features = out_features = C = 16`；
- 输出层用 `Linear(C, vocab)`，所以 `in_features = C = 16`，`out_features = vocab = 68`。

因此正文写“$C$（特征维）”时，不要用 `in_features` 代替；只有描述某个 `Linear` 的入/出宽度时，才用 `in_features` / `out_features`。

## 同一个量的别名

- $C$ = `d_model` = `WIDTH`（16）
- `vocab` = `vocab_size` = `VOCAB_SIZE`（68）
- $B$ = 张量第 0 维
- $H$ = `n_heads`（2）
- $D$ = `head_dim` = `C / H`（8）

## 第 2 章 tokenizer 的短变量

表中的取值来自 2.3 的英中教学语料；第 1 章的取值见上面的表。

|符号|含义|第 2 章取值|代码名|首次出现|
|---|---|---:|---|---|
|$S$|特殊 token 数|3|`len(special_tokens)`|[2.3](course/ch02/2.3.md)|
|$A$|初始码点数|143|`len(initial_tokens)`|[2.3](course/ch02/2.3.md)|
|$M$|合并新增的 token 数|366|`len(vocabulary) - len(special_tokens) - len(initial_tokens)`|[2.3](course/ch02/2.3.md)|
|$K_m$|合并规则数|366|`len(merges)`|[2.2](course/ch02/2.2.md)|
|$V$|词表大小|512|`vocab_size`|[2.3](course/ch02/2.3.md)|
|$N$|参与合并统计的符号总数|随合并减少|—|[2.2](course/ch02/2.2.md)|
|$R$|压缩率，字符数除以 token 数|英文样例 5.50，中文样例 2.33；留出句 1.50–3.90|`compression_ratio`|[2.6](course/ch02/2.6.md)|
|$P$|模型参数量|旧词表 5,824；新词表 12,928|`sum(parameter.numel() ...)`|[2.7](course/ch02/2.7.md)|

$M$ 是“新增的 token 数”，不是“调用合并的次数”：如果两次合并得到同一个字符串，第二次不会让词表变大。$K_m$ 是合并规则数；本章两者都是 366，但概念不同。$S + A$ 是 2.3 的初始词表（3 + 143 = 146），$V = S + A + M$。

## 第 3 章 3.1 的短变量

3.1 只做评估，不训练；表中数值来自第 2 章 `TinyGPT`（12,928 参数）和均匀预测，不是 toy stack 的权重。

|符号|含义|3.1 取值|代码名|首次出现|
|---|---|---|---|---|
|$p_i$|第 $i$ 对样例中模型给正确目标的概率|随输入和权重变化；随机权重下约 $1/512$|`log_probabilities`（$\log p$）、`selected`（目标 $\log p$）|[3.1](course/ch03/3.1.md)|
|$N_t$|参与平均的目标 token 数|7|`len(NEXT_TOKEN_PAIRS)`|[3.1](course/ch03/3.1.md)|
|$L$|7 对上的平均损失 $-(1/N_t)\sum\log p_i$|seed 7 `6.247080`；seed 1 `6.226605`；均匀 `6.238325`|`average_loss(seed)`|[3.1](course/ch03/3.1.md)|

第 2 章的 $N$ 是 tokenizer 的符号总数；本章用 $N_t$ 表示参与平均的目标 token 数，避免混用。3.1 没有步长、梯度或更新；这些变量从 3.2 开始出现。

## 第 3 章 3.2 的短变量

|符号|含义|3.2 取值/形状|代码名|首次出现|
|---|---|---|---|---|
|$h$|中心差分步长；在导数定义里是极限变量|$10^{-6}$（误差表也取 $10^{-2}$、$10^{-9}$）|`finite_difference(..., h=...)`|[3.2](course/ch03/3.2.md)|
|$dY$|上游梯度|与 $Y$ 同形状|`grad_output`、`dY`|[3.2](course/ch03/3.2.md)|
|$\alpha$|固定步长（学习率）|0.1|`step_size`|[3.2](course/ch03/3.2.md)|
|$dW$|`Linear` 权重的梯度|与 $W$ 同形状|`dW`、`analytic_weight`、`grad_weight`|[3.2](course/ch03/3.2.md)|
|$db$|`Linear` 偏置的梯度|与 $b$ 同形状|`db`、`analytic_bias`、`grad_bias`|[3.2](course/ch03/3.2.md)|
|$dX$|`Linear` 输入的梯度|与 $X$ 同形状|`dX`、`analytic_input`|[3.2](course/ch03/3.2.md)|
|$dO$|stage 2 logits 的上游梯度|形状 `[7, 512]`|`grad_logits`|[3.2](course/ch03/3.2.md)|
|$G$|stage 2 的隐藏激活|形状 `[7, 32]`|`hidden_activations`|[3.2](course/ch03/3.2.md)|
|$O$|stage 2 的 logits|形状 `[7, 512]`|`model.forward`|[3.2](course/ch03/3.2.md)|
|$W_{\text{out}}$|stage 2 的输出层权重|形状 `[32, 512]`|`model.output.weight`|[3.2](course/ch03/3.2.md)|

$h$ 在导数定义里趋于 0，在有限差分里取固定的 $10^{-6}$；它不是第 1 章 LayerNorm 分母里的 `eps`，也不是 1.4 节的位置向量 $h_t$ 或 1.6 节的头数 $H$。3.2 的梯度步长是 $\alpha$；$N_t$ 仍是 3.1 节的 7 个目标 token。3.2 的 $G$、$O$ 只用于 stage 2，避免与第 1 章的 $Z$ 和 1.3 节的 $o$ 混用。第 2 章的 $N$ 仍是 tokenizer 符号总数。


## 第 3 章 3.3 的对象与字段

|名称|含义|形状/取值|代码名|首次出现|
|---|---|---|---|---|
|`Parameter`|参数容器|保存一份 `value` 和一份同形状 `grad`|`Parameter`|[3.3](course/ch03/3.3.md)|
|`value`|参数值|与参数本身同形状|`parameter.value`|[3.3](course/ch03/3.3.md)|
|`grad`|梯度缓冲|与 `value` 同形状，初始全零|`parameter.grad`|[3.3](course/ch03/3.3.md)|
|`zero_grad()`|清零方法|把 `grad` 原地清零，返回 `None`|`parameter.zero_grad()`|[3.3](course/ch03/3.3.md)|
|`numel()`|元素个数|`value.numel()` 的整数结果|`parameter.numel()`|[3.3](course/ch03/3.3.md)|


## 第 3 章 3.4 的短变量

|符号|含义|3.4 取值/形状|代码名|首次出现|
|---|---|---|---|---|
|$X_{\text{flat}}$|展平后的输入|`[B*T, in_features]`|`input_rows`|[3.4](course/ch03/3.4.md)|
|$dY_{\text{flat}}$|展平后的上游梯度|`[B*T, out_features]`|`grad_rows`|[3.4](course/ch03/3.4.md)|
|$dX_{\text{flat}}$|展平后的输入梯度|`[B*T, in_features]`，再 reshape 回输入形状|`grad_input`|[3.4](course/ch03/3.4.md)|
|$dE$|`Embedding` 权重的梯度|与 `weight` 同形状，形状 `[V, C]`|`embedding.weight.grad`|[3.4](course/ch03/3.4.md)|


## 第 3 章 3.5 的短变量

|符号|含义|3.5 取值/形状|代码名|首次出现|
|---|---|---|---|---|
|$\hat{x}$|标准化后的输入|与输入同形状，`[B,T,C]`|`normalized`、`x_hat`|[3.5](course/ch03/3.5.md)|
|$s$|$\sqrt{\sigma^2+\epsilon}$|`[..., 1]`|`inverse_std` 存 $1/s$|[3.5](course/ch03/3.5.md)|
|$d\hat{x}$|对标准化输出的梯度|与 $\hat{x}$ 同形状|`grad_normalized`|[3.5](course/ch03/3.5.md)|
|$d\gamma$|`gain` 的梯度|`[C]`|`gain.grad`、`grad_gain`|[3.5](course/ch03/3.5.md)|
|$d\beta$|`bias` 的梯度|`[C]`|`bias.grad`、`grad_bias`|[3.5](course/ch03/3.5.md)|


## 第 3 章 3.6 的短变量

|符号|含义|3.6 取值/形状|代码名|首次出现|
|---|---|---|---|---|
|$G(x)$|精确 GELU|与输入同形状|`GELU.forward`|[3.6](course/ch03/3.6.md)|
|$\Phi(x)$|标准正态 CDF|与输入同形状|`cdf`|[3.6](course/ch03/3.6.md)|
|$\varphi(x)$|标准正态 PDF|与输入同形状|`density`|[3.6](course/ch03/3.6.md)|
|$G'(x)$|GELU 导数|与输入同形状|`grad_input`|[3.6](course/ch03/3.6.md)|


## 第 3 章 3.7 的短变量

|符号|含义|3.7 取值/形状|代码名|首次出现|
|---|---|---|---|---|
|$V$|词表大小|512|`logits.shape[-1]`|[3.7](course/ch03/3.7.md)|
|$N_t$|参与平均的目标位置数|7（stage7）或 5/4（序列检查）|`targets.numel()`|[3.7](course/ch03/3.7.md)|
|$p$|softmax 概率|与 logits 同形状|`probabilities`|[3.7](course/ch03/3.7.md)|
|$S$|softmax 分母|$\sum_k e^{z_k}$|`S`|[3.7](course/ch03/3.7.md)|
|$J$|softmax 雅可比|$V\times V$|`J`|[3.7](course/ch03/3.7.md)|
|$\delta_{ij}$|克罗内克 delta|$i=j$ 时为 1|`—`|[3.7](course/ch03/3.7.md)|
|$\operatorname{PPL}$|困惑度|$e^L$|`torch.exp(loss)`|[3.7](course/ch03/3.7.md)|

## 第 4 章 4.1 的短变量

|符号|含义|4.1 取值/形状|代码名|首次出现|
|---|---|---|---|---|
|$A$|因果注意力权重（softmax 输出）|`[B,H,T,T]`；固定样例 `[2,2,3,3]`，严格上三角为 0|`cache["weights"]`|[4.1](course/ch04/4.1.md)|
|$V$|每头的 value（`v_proj` 之后拆头）|`[B,H,T,D]`；固定样例 `[2,2,3,4]`|`cache["v"]`|[4.1](course/ch04/4.1.md)（前向见 [1.6](course/ch01/1.6.md)）|
|$O$|上下文加权求和输出 $O = A V$|`[B,H,T,D]`；固定样例 `[2,2,3,4]`|`attended`（4.2 拼头前）|[4.1](course/ch04/4.1.md)|
|$dO$|上下文的上游梯度|与 $O$ 同形状|`grad_context`|[4.1](course/ch04/4.1.md)|
|$dA$|损失对注意力权重 $A$ 的梯度|与 $A$ 同形状|`grad_weights`|[4.1](course/ch04/4.1.md)|
|$dV$|损失对 value $V$ 的梯度|与 $V$ 同形状|`grad_values`|[4.1](course/ch04/4.1.md)|
|$dS$|对 softmax 输入的梯度|与 $A$ 同形状；严格上三角为 0|`grad_scores`|[4.1](course/ch04/4.1.md)|

4.1 的 $A$ 是注意力权重，不同于 2.3 的初始码点数 $A$；$O$ 是注意力上下文输出 $O = A V$，不同于 3.2 的 stage 2 logits $O$；$dO$ 是注意力上下文的上游梯度，也不同于 3.2 的 stage 2 logits 梯度 $dO$；$dS$ 是 softmax 输入的梯度，不是 3.7 的 softmax 分母 $S$。单行推导里的 $s$、$a$、$da$ 分别是 softmax 输入、输出和上游梯度的一行，不引入新的全局量。
