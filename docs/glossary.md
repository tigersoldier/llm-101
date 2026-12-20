# 术语表

本书术语按首次出现顺序列出。中文一栏给出常见译法；“不译”表示没有公认中文译名，保留英文。最后一列给出首次介绍或实现该术语的小节；该小节已有页面时给链接，尚未写的先标节号。本表目前覆盖第 1–3 章已上线的小节和 4.1；后续章节的新术语按首次出现顺序追加。

|术语|中文|说明|详细介绍|
|---|---|---|---|
|model|模型|把输入加工成输出的程序；本书指这个很小的语言模型|[1.1](course/ch01/1.1.md)|
|transformer|不译|第 1 章要搭的模型结构；没有公认中文译名，保留英文|[第 1 章总览](course/ch01/index.md)（1.8 组装）|
|tokenizer|分词器、标记器、词元切分器|把文本切成 token，并把 token 映射成编号|[1.2](course/ch01/1.2.md)|
|token|词元、标记|切分后的最小单位；本章按单个字符切|[1.2](course/ch01/1.2.md)|
|vocabulary|词表、词汇表|所有可选 token 的清单|[1.2](course/ch01/1.2.md)|
|token id|词元编号|token 在词表里的位置，简称编号|[1.2](course/ch01/1.2.md)|
|special token|特殊词元、特殊符号|有固定用途的 token，如 `<unk>`、`<bos>`、`<eos>`|[1.2](course/ch01/1.2.md)|
|`<unk>`|未知词元|unknown 的缩写；词表外字符的替身|[1.2](course/ch01/1.2.md)|
|`<bos>`|起始词元|beginning of sequence 的缩写；标出输入的开头|[1.2](course/ch01/1.2.md)|
|`<eos>`|结束词元|end of sequence 的缩写；标出输入的结尾|[1.2](course/ch01/1.2.md)|
|word-level|词级|以整词为切分单位，词表通常有几万到几十万个词|[1.2](course/ch01/1.2.md)|
|RNN|循环神经网络|recurrent neural network；按时间步处理序列的神经网络|[1.2](course/ch01/1.2.md)|
|OOV|未登录词、未收录词|out-of-vocabulary；正文首次定义在 2.6：编码时不在初始码点表里的码点，一个码点映射成一个 `<unk>`|[2.6](course/ch02/2.6.md)|
|OOV rate|OOV 率|`<unk>` 数除以字符数；本节的覆盖率是 1 减去 OOV 率|[2.6](course/ch02/2.6.md)|
|character-level|字符级|以单个字符为切分单位，本章词表有 68 个符号|[1.2](course/ch01/1.2.md)|
|tensor|张量|多维数组；每一维长度固定，二维就是矩阵|[1.3](course/ch01/1.3.md)|
|shape|形状|张量每一维的长度，如 `[T, C]`|[1.3](course/ch01/1.3.md)|
|feature|特征|特征向量的一维；本章 `C = 16`|[1.3](course/ch01/1.3.md)|
|feature vector|特征向量|一个位置的 `C` 个数字组成的一行；`[T, C]` 的每一行|[1.3](course/ch01/1.3.md)|
|one-hot|独热编码|词表大小维的向量，只有一个位置是 1，其余是 0|[1.3](course/ch01/1.3.md)|
|embedding|嵌入表、嵌入|embed 是“嵌入”；把离散 token 放进连续向量空间；表是 embedding table，行是 embedding vector|[1.3](course/ch01/1.3.md)|
|forward|前向计算（forward pass）|从输入算到输出的一次计算；代码里的 `forward()` 是这个计算的方法名，反向是 `backward`。正文用“前向计算”，不把“前向”当动词。|[1.3](course/ch01/1.3.md)|
|backward|反向、反向传播|从输出或损失算回参数；第 3 章展开|[1.3](course/ch01/1.3.md)|
|weight|权重|模型里可调整的矩阵；Embedding 的表就是一张权重|[1.3](course/ch01/1.3.md)|
|output matrix|输出矩阵|把输出向量变成词表分数的矩阵，形状 `[16, 68]`；本节固定，1.8 改为共享嵌入并可训练|[1.3](course/ch01/1.3.md)|
|score|分数|输出矩阵给每个词表编号的得分；最高分对应答案|[1.3](course/ch01/1.3.md)|
|distributional hypothesis|分布假说|一个词的意思由它常出现的上下文决定；上下文相似的词意义相近|[1.3](course/ch01/1.3.md)|
|word2vec|不译|Mikolov 等 2013 年提出的词向量训练方法；用上下文预测目标词或反过来，把词学成稠密向量|[1.3](course/ch01/1.3.md)|
|position embedding|位置嵌入|为每个位置学一行可加向量，让模型知道顺序|[1.4](course/ch01/1.4.md)|
|position id|位置编号|序列中的位置 0..T-1，不是 token id|[1.4](course/ch01/1.4.md)|
|padding|填充|用填充符把不同长度的序列补齐到同一长度|[1.4](course/ch01/1.4.md)|
|context length|上下文长度|模型一次最多处理的位置数；本章 16|[1.4](course/ch01/1.4.md)|
|batch|批次|同时处理的一组输入；batch size 是批次大小，第一维 `B` 叫批次维；也说一批、批量处理|[1.4](course/ch01/1.4.md)|
|absolute position|绝对位置|位置表按 0、1、… 的绝对编号取行|[1.4](course/ch01/1.4.md)|
|relative position|相对位置|用两个位置的差表示距离；相对方案更容易外推|[1.4](course/ch01/1.4.md)|
|sinusoidal position encoding|正弦位置编码|原论文用固定正弦函数生成位置向量，不训练|[1.4](course/ch01/1.4.md)|
|LayerNorm|层归一化|Layer Normalization；对每个位置最后一维求均值/方差，再缩放平移|[1.5](course/ch01/1.5.md)|
|GELU|高斯误差线性单元|Gaussian Error Linear Unit；用 erf 或 tanh 近似的平滑激活|[1.5](course/ch01/1.5.md)|
|activation|激活函数|逐元素的非线性函数，如 ReLU、GELU|[1.5](course/ch01/1.5.md)|
|gain|增益|LayerNorm 的缩放参数，初始为 1|[1.5](course/ch01/1.5.md)|
|bias|偏置|归一化/线性层里的可学习偏移|[1.5](course/ch01/1.5.md)|
|Pre-LN|前置层归一化|先 LayerNorm 再进子层；与 Post-LN 相对|[1.7](course/ch01/1.7.md)|
|Post-LN|后置层归一化|先子层和残差再 LayerNorm|[1.7](course/ch01/1.7.md)|
|subLayer|子层|block 里的注意力或 MLP 分支；1.7 组装|[1.7](course/ch01/1.7.md)|
|ReLU|线性整流单元|Rectified Linear Unit；max(0,x)|[1.5](course/ch01/1.5.md)|
|BatchNorm|批归一化|Batch Normalization；沿批次维求统计量|[1.5](course/ch01/1.5.md)|
|sigmoid|S 形函数|把实数压到 0–1 的平滑函数|[1.5](course/ch01/1.5.md)|
|tanh|双曲正切|把实数压到 -1–1 的平滑函数|[1.5](course/ch01/1.5.md)|
|ELU|指数线性单元|Exponential Linear Unit；负数区平滑的 ReLU 变体|[1.5](course/ch01/1.5.md)|
|warmup|预热|训练初期把学习率从小逐渐调大|[1.5](course/ch01/1.5.md)|
|erf|误差函数|高斯积分的误差函数；GELU 的精确式用它|[1.5](course/ch01/1.5.md)|
|internal covariate shift|内部协变量偏移|深层网络各层输入分布随训练变化|[1.5](course/ch01/1.5.md)|
|vanishing gradient|梯度消失|深层网络反传时梯度逐层变小|[1.5](course/ch01/1.5.md)|
|running statistics|滑动统计量|BatchNorm 在训练中累积、推理时使用的均值/方差|[1.5](course/ch01/1.5.md)|
|epsilon|小常数|加在方差上防止除零；本章 1e-5|[1.5](course/ch01/1.5.md)|
|linear|线性层|`y = xW + b`；linear 指每个输出是输入的线性组合（有 `b` 时严格说是仿射）|[1.6](course/ch01/1.6.md)|
|attention|注意力|让每个位置按相关程度加权读取其他位置|[1.6](course/ch01/1.6.md)|
|self-attention|自注意力|query/key/value 都来自同一串输入的注意力|[1.6](course/ch01/1.6.md)|
|query|查询|当前位置发出的“我想找什么”向量|[1.6](course/ch01/1.6.md)|
|key|键|每个位置提供的“我有什么标签”向量|[1.6](course/ch01/1.6.md)|
|value|值|每个位置实际被读取的向量|[1.6](course/ch01/1.6.md)|
|softmax|归一化指数|把一组分数变成和为 1 的权重|[1.6](course/ch01/1.6.md)|
|causal mask|因果掩码|把未来位置的分数填成 -inf，保证只能看前面|[1.6](course/ch01/1.6.md)|
|multi-head|多头|把 C 维拆成 H 个头并行做注意力|[1.6](course/ch01/1.6.md)|
|head|头|多头里的一个 D 维注意力子空间|[1.6](course/ch01/1.6.md)|
|scaled dot-product|缩放点积|QK^T/sqrt(D) 的打分方式|[1.6](course/ch01/1.6.md)|
|hidden state|隐藏状态|中间层输出的 `[B, T, C]` 数字|[1.8](course/ch01/1.8.md)|
|block|块、层块|两个残差子层（注意力 + MLP）组成的一层；本章叠 2 层|[1.7](course/ch01/1.7.md)|
|residual connection|残差连接|把输入直接加回子层输出：y = x + F(x)；何恺明（Kaiming He）等 2015 在 ResNet 提出|[1.7](course/ch01/1.7.md)|
|MLP|多层感知机|multi-layer perceptron；也叫前馈网络（feed-forward network，FFN）；本章 Linear → GELU → Linear|[1.7](course/ch01/1.7.md)|
|feed-forward network|前馈网络|FFN；block 里的逐位置 MLP 子层|[1.7](course/ch01/1.7.md)|
|perceptron|感知机|早期线性阈值单元；单层学不会 XOR|[1.7](course/ch01/1.7.md)|
|XOR|异或|两个输入不同时为 1，相同时为 0|[1.7](course/ch01/1.7.md)|
|hidden layer|隐藏层|MLP 中间那层；把输入特征混合成新特征|[1.7](course/ch01/1.7.md)|
|universal approximation theorem|万能近似定理|足够宽的一层隐藏层可以逼近连续函数|[1.7](course/ch01/1.7.md)|
|weight tying|权重绑定、共享嵌入|输入词嵌入和输出矩阵共用同一张 [vocab, C] 表|[1.8](course/ch01/1.8.md)|
|logits|未归一化分数|logit 是 softmax 之前的原始分数；每个位置、每个词表编号一个；形状 [B, T, vocab]；argmax 前不 softmax|[1.8](course/ch01/1.8.md)|
|argmax|取最大值的下标|取 logits 最大的词表编号|[1.8](course/ch01/1.8.md)|
|parameter|参数|模型里可调整的数字；本章数清 5,824 个；`Parameter` 类和梯度缓冲第 3 章|[1.8](course/ch01/1.8.md)|
|autograd|自动求导|PyTorch 的自动微分机制；本书不用|第 3 章|
|BPE|Byte Pair Encoding，字节对编码|从码点开始，反复合并语料中最高频的相邻对来学习子词|[2.2](course/ch02/2.2.md)|
|subword|子词、子词单元|介于字符和整词之间的切分单位；常见片段可以单独成 token|[2.2](course/ch02/2.2.md)|
|code point|码点|Unicode 给一个字符的编号；Python 的 `str` 按码点迭代|[2.2](course/ch02/2.2.md)|
|adjacent pair|相邻对|序列中两个连续符号组成的有序对，例如 `('l','o')`|[2.2](course/ch02/2.2.md)|
|merge|合并|把一个相邻对替换成一个新符号；本章的合并只在符号串上进行|[2.2](course/ch02/2.2.md)|
|merge rank|合并顺序、合并秩|合并在有序列表中的位置；编码时按 rank 从小到大重放|[2.2](course/ch02/2.2.md)|
|byte-level BPE|字节级 BPE|从 UTF-8 字节而不是码点开始合并；本章只解释，不实现|[2.2](course/ch02/2.2.md)|
|WordPiece|不译|按合并后语料出现概率的提升选择合并的子词方法；常见于 BERT 一类模型|[2.2](course/ch02/2.2.md)|
|Unigram|不译|先准备大候选表，再按概率删减的子词方法|[2.2](course/ch02/2.2.md)|
|initial alphabet|初始码点表|训练语料中出现过的所有不同码点；按字典序放在特殊 token 之后，代码里叫 `initial_tokens`|[2.3](course/ch02/2.3.md)|
|vocabulary training|词表训练|用语料统计合并并排定 token 与 id；没有参数、损失或反向传播|[2.3](course/ch02/2.3.md)|
|special-token order|特殊 token 顺序|特殊 token 排在词表最前面，id 由给定顺序决定|[2.3](course/ch02/2.3.md)|
|sentinel|哨兵|用于阻断合并或标记缺失的保留符号；本章的哨兵是 NUL|[2.4](course/ch02/2.4.md)|
|round trip|往返|文本编码成 id 再解码回文本；未知字符会丢失|[2.4](course/ch02/2.4.md)|
|serialization|序列化、保存加载|把 tokenizer 的原料写成 JSON，加载时重建词表|[2.4](course/ch02/2.4.md)|
|UTF-8|不译|Unicode 码点的字节编码；2.2 扩展阅读用于对比字节级 BPE|[2.2](course/ch02/2.2.md)|
|doubly linked list|双向链表|每个节点同时有 `prev` 和 `next`，合并只改局部链接|[2.5](course/ch02/2.5.md)|
|node|节点|链表里的一个当前符号，带 `prev`、`next`、`alive`、`node_id` 和 `version`|[2.5](course/ch02/2.5.md)|
|version|版本号|节点参与合并或被删除时加一的整数；用来判断堆项是否过期|[2.5](course/ch02/2.5.md)|
|candidate|候选|链表里真实相邻、且该 pair 在 merge rank 表中的两个节点|[2.5](course/ch02/2.5.md)|
|min-heap|最小堆|每次取出最小元素的堆；候选按 `(rank, left.node_id, left.version, right.node_id, right.version)` 排序|[2.5](course/ch02/2.5.md)|
|lazy deletion|惰性删除|不主动删除旧候选，弹出时检查版本和邻接关系再丢弃|[2.5](course/ch02/2.5.md)|
|automaton|自动机|读入符号、按转移改变状态的模型|[2.5](course/ch02/2.5.md)|
|DFA|确定性有限自动机|deterministic finite automaton；每个状态对同一个输入符号至多有一条转移|[2.5](course/ch02/2.5.md)|
|FST|有限状态换能器|finite-state transducer；在转移或接受状态上附带输出|[2.5](course/ch02/2.5.md)|
|Aho–Corasick|多模式匹配自动机|Aho 和 Corasick 1975 年提出；一次扫描同时匹配多个模式|[2.5](course/ch02/2.5.md)|
|trie|字典树、前缀树|按字符分层保存字符串集合的树|[2.5](course/ch02/2.5.md)|
|joint vocabulary|联合词表、共享词表|英文和中文共用同一套 token 与 id，不按语言分表，也不加语言控制 token|[2.6](course/ch02/2.6.md)|
|compression ratio|压缩率|字符数除以 token 数；一个 token 平均覆盖多少码点|[2.6](course/ch02/2.6.md)|
|coverage|覆盖率|输入中能被词表表示的码点比例；本章按 1 减去 OOV 率计算|[2.6](course/ch02/2.6.md)|
|token budget|token 预算|训练或评估时允许的 token 总数；同样预算下，压缩率越高，能容纳的字符越多|[2.6](course/ch02/2.6.md)|
|fertility|切分率|平均每个词或字符被切成多少 token；按字符计时是压缩率的倒数，按词计时统计单位不同|[2.6](course/ch02/2.6.md)|
|regression test|回归测试|用固定输入和固定期望输出检查已有行为没有改变|[2.7](course/ch02/2.7.md)|
|checkpoint|检查点|训练过程中保存的权重快照；换词表时形状必须匹配|[2.7](course/ch02/2.7.md)|
|absolute tolerance|绝对容差|比较浮点结果时允许的绝对误差，代码里写 `atol`；本章回归用 `atol=1e-6`|[2.7](course/ch02/2.7.md)|
|relative tolerance|相对容差|比较浮点结果时允许的相对误差，代码里写 `rtol`；本章回归用 `rtol=0`，不做相对缩放|[2.7](course/ch02/2.7.md)|
|next-token|下一个 token|根据前面的 token 预测下一个 token；3.1 用它构造 7 对评估数据，3.2 起的 toy stack 也用它|[3.1](course/ch03/3.1.md)|
|training|训练|用数据调整参数，使训练数据上的平均损失变小；3.1 只给工作定义，不规定更新方法|[3.1](course/ch03/3.1.md)|
|cross-entropy|交叉熵|正确目标的负对数概率；3.1 先用 $-\log p$ 的 7 对例子，3.7 推广到稳定的 512 类 softmax 交叉熵|[3.1](course/ch03/3.1.md)|
|loss|损失|衡量预测与目标差距的标量；3.1 用正确目标概率的 $-\log p$ 再平均，3.7 正式实现稳定 softmax 交叉熵|[3.1](course/ch03/3.1.md)|
|average loss|平均损失|每个目标 token 的损失取平均；3.1 用它把 7 对样例汇总成一个标量|[3.1](course/ch03/3.1.md)|
|negative log-likelihood|负对数似然|正确目标概率的负对数；和交叉熵在单标签分类里是同一个量|[3.1](course/ch03/3.1.md)|
|objective|目标函数、目标|训练要最小化（或最大化）的标量；3.1 用平均 loss 作为目标|[3.1](course/ch03/3.1.md)|
|baseline|基线、参照|用来比较的固定结果；3.1 用均匀预测和另一组随机权重作参照|[3.1](course/ch03/3.1.md)|
|uniform prediction|均匀预测|给词表里每个 token 相同概率的参照预测；512 词表时 loss 为 $\ln 512$|[3.1](course/ch03/3.1.md)|
|gradient|梯度|损失对参数的局部斜率/方向；3.1 不使用，正式定义和链式法则在 3.2|[3.2](course/ch03/3.2.md)|
|step size|步长|每次更新参数时走的距离；3.2 的 stage 训练先用固定步长，第 5 章正式讲学习率|[3.2](course/ch03/3.2.md)|
|update|更新|沿负梯度方向改参数；3.2 起才出现，优化器在第 5 章|[3.2](course/ch03/3.2.md)|
|generalization|泛化|模型在训练集之外数据上的表现；训练 loss 下降不等于泛化|[3.1](course/ch03/3.1.md)|
|validation set|验证集|留出、不参与训练的数据，用来观察泛化；评估细节在第 11 章|[3.1](course/ch03/3.1.md)|
|perplexity|困惑度|平均每个 token 交叉熵的指数，越小表示模型对目标 token 越不意外；3.7 正式定义|[3.7](course/ch03/3.7.md)|
|inference|推理|用固定参数产生输出，不更新参数；生成细节在第 9 章|[第 9 章（计划）](course/roadmap.md)|
|toy stack|教学模型栈|本章用于梯度/损失检查的小模型：Embedding、Linear、LayerNorm、GELU 逐步接入；不是 TinyGPT|[3.2](course/ch03/3.2.md)|
|stage|训练阶段|本章每节对应的训练快照；3.2 产生 stage2，3.3–3.8 从 stage2 开始；3.1 不训练|[3.2](course/ch03/3.2.md)|
|derivative|导数|一个标量函数对一个变量的局部斜率；本章用 $f'(1)=8$ 和 $(2x+1)^2$ 演示|[3.2](course/ch03/3.2.md)|
|difference quotient|差商|函数值之差除以自变量之差；导数是差商的极限|[3.2](course/ch03/3.2.md)|
|partial derivative|偏导数|固定其他变量时，标量函数对一个变量的斜率|[3.2](course/ch03/3.2.md)|
|chain rule|链式法则|复合函数的总导数等于各段局部导数相乘；反向传播按相反顺序乘|[3.2](course/ch03/3.2.md)|
|upstream gradient|上游梯度|从输出方向传到当前层的梯度，记作 $dY$；再乘当前层的局部导数|[3.2](course/ch03/3.2.md)|
|local derivative|局部导数|一层自己的导数；逐元素函数、矩阵乘法、查表的局部导数形式不同|[3.2](course/ch03/3.2.md)|
|finite difference|有限差分|用两次函数值估计导数；中心差分误差通常为 $O(h^2)$|[3.2](course/ch03/3.2.md)|
|central difference|中心差分|$(f(x+h)-f(x-h))/(2h)$，两侧都取，误差比前向差分小|[3.2](course/ch03/3.2.md)|
|relative error|相对误差|$\lvert a-n\rvert/(\lvert a\rvert+\lvert n\rvert+10^{-12})$，用于比较不同尺度的梯度|[3.2](course/ch03/3.2.md)|
|gradient check|梯度检查|用有限差分独立验证解析梯度；不是训练算法|[3.2](course/ch03/3.2.md)、[3.8](course/ch03/3.8.md)|
|numerical differentiation|数值微分|只扰动输入、用函数值估计导数，例如有限差分|[3.2](course/ch03/3.2.md)|
|symbolic differentiation|符号微分|对公式本身用求导规则生成新公式|[3.2](course/ch03/3.2.md)|
|automatic differentiation|自动微分|沿计算图记录局部导数，再用链式法则反向累积|[3.2](course/ch03/3.2.md)|
|reverse-mode AD|反向模式自动微分|从输出往输入累积 adjoint，是 PyTorch `backward()` 的核心|[3.2](course/ch03/3.2.md)|
|adjoint|反向累积量、伴随|反向传播中某个中间量的梯度，例如 $dL/dc$|[3.2](course/ch03/3.2.md)|
|Parameter|参数容器|保存 `value` 和同形状 `grad` 的手写对象；不接入 autograd，不是 `torch.nn.Parameter`|[3.3](course/ch03/3.3.md)|
|value|参数值|`Parameter` 中可被 `forward` 读取、被更新修改的张量|[3.3](course/ch03/3.3.md)|
|grad|梯度缓冲|与 `value` 同形状，累加 $\partial L/\partial \text{value}$|[3.3](course/ch03/3.3.md)|
|zero_grad|梯度清零|在下一轮反向传播前，把 `grad` 原地清零|[3.3](course/ch03/3.3.md)|
|numel|元素个数|返回 `value` 中标量元素的个数，用于参数量统计|[3.3](course/ch03/3.3.md)|
|scatter-add|散射累加|按索引把源张量的行加到目标张量的对应行；重复索引会累加|[3.4](course/ch03/3.4.md)|
|index_add_|索引加法|PyTorch 的原地散射累加方法，`index_add_(dim, index, source)`|[3.4](course/ch03/3.4.md)|
|flatten|展平|把前导维合成一行一个位置，便于矩阵乘法；反向再 reshape 回来|[3.4](course/ch03/3.4.md)|
|mean correction|均值修正|LayerNorm 反向中减去 $\operatorname{mean}(dX̂)$ 的项，因为改变一个输入会改变均值|[3.5](course/ch03/3.5.md)|
|variance correction|方差修正|LayerNorm 反向中减去 $\hat{x}\cdot\operatorname{mean}(dX̂\cdot\hat{x})$ 的项，因为改变一个输入会改变方差|[3.5](course/ch03/3.5.md)|
|zero-sum property|零和性质|LayerNorm 的 $dX$ 在同一位置的 $C$ 个特征上求和为 0，用来检查均值修正|[3.5](course/ch03/3.5.md)|
|rsqrt|平方根倒数|$1/\sqrt{x}$ 的库函数；LayerNorm 用它算 $1/\sqrt{\sigma^2+\epsilon}$|[3.5](course/ch03/3.5.md)|
|CDF|累积分布函数|cumulative distribution function；$\Phi(x)$ 是标准正态变量小于等于 $x$ 的概率|[3.6](course/ch03/3.6.md)|
|PDF|概率密度函数|probability density function；$\varphi(x)$ 是标准正态分布的密度|[3.6](course/ch03/3.6.md)|
|GELU derivative|GELU 导数|精确式 $G'(x)=\Phi(x)+x\varphi(x)$|[3.6](course/ch03/3.6.md)|
|log-sum-exp|对数求和指数|$\log\sum_j e^{z_j}$ 的数值稳定计算；softmax 的分母| [3.7](course/ch03/3.7.md)|
|gather|按索引取值|PyTorch 的 `gather(dim, index)`，按索引从张量取元素|[3.7](course/ch03/3.7.md)|
|next-token shift|下一 token 错位|输入 `ids[:-1]`、目标 `ids[1:]`，位置 $t$ 预测下一位|[3.7](course/ch03/3.7.md)|
|Jacobian|雅可比矩阵|多元向量函数的全部一阶偏导；softmax 的是 $J_{ij}=p_i(\delta_{ij}-p_j)$|[3.7](course/ch03/3.7.md)|
|Kronecker delta|克罗内克 delta|$\delta_{ij}=1$ 当 $i=j$，否则为 0|[3.7](course/ch03/3.7.md)|
|vector-Jacobian product|向量—雅可比乘积|向量函数的雅可比矩阵与上游向量梯度的乘积；softmax 的 VJP 是 $dS=A\odot(dA-\operatorname{rowsum}(dA\odot A))$|[4.1](course/ch04/4.1.md)|
