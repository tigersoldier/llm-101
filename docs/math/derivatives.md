# 番外 B：导数与微分

导数是“局部变化率”。在语言模型里，它回答的问题是：某个参数或某个中间量改变一点点，标量 loss 会改变多少？这一节把导数、偏导数、微分和链式法则串起来，并说明本书的梯度记号。

## 导数：一元函数的变化率

设 $f(x)$ 是一个一元函数。在 $x$ 处给自变量一个小增量 $h$，函数值的变化是 $f(x+h)-f(x)$。差商是

$$
\frac{f(x+h)-f(x)}{h}.
$$

让 $h$ 趋近 0，如果差商有极限，这个极限就叫 $f$ 在 $x$ 处的导数（derivative）：

$$
f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}.
$$

几何上，导数是曲线在这一点切线的斜率。$f'(x)>0$ 表示 $x$ 增大时函数增大；$f'(x)<0$ 表示 $x$ 增大时函数减小。

例如

$$
f(x)=3x^2+2x-1.
$$

先算增量：

$$
f(x+h)-f(x)=6xh+3h^2+2h.
$$

除以 $h$：

$$
\frac{f(x+h)-f(x)}{h}=6x+3h+2.
$$

令 $h\to0$：

$$
f'(x)=6x+2.
$$

在 $x=1$ 处，$f'(1)=8$。意思是：在 $x=1$ 附近，$x$ 增加 $0.001$，$f$ 大约增加 $0.008$。如果沿负方向改，函数会下降。

## 常见求导规则

|规则|公式|例子|
|---|---|---|
|常数|$(c)'=0$|$(7)'=0$|
|幂|$(x^n)'=nx^{n-1}$|$(x^3)'=3x^2$|
|和|$(u+v)'=u'+v'$|$(x^2+3x)'=2x+3$|
|常数倍|$(cu)'=cu'$|$(5x^2)'=10x$|
|乘积|$(uv)'=u'v+uv'$|$(x^2e^x)'=2xe^x+x^2e^x$|
|商|$\left(\frac{u}{v}\right)'=\frac{u'v-uv'}{v^2}$|$\left(\frac{x}{x+1}\right)'=\frac{1}{(x+1)^2}$|
|链式|$\frac{d}{dx}f(g(x))=f'(g(x))g'(x)$|$((2x+1)^2)'=4(2x+1)$|

链式法则的例子在 $x=1$ 处给出 $4\cdot3=12$。它不是“把两个导数相乘”这么简单的一句话，而是“外层函数在里层函数的值处求导，再乘里层函数的导数”。

## 偏导数与梯度

多变量函数有多个输入。对 $f(x,y)$ 求 $\partial f/\partial x$ 时，把 $y$ 当成常数；求 $\partial f/\partial y$ 时，把 $x$ 当成常数。这个“偏”就是“固定其他变量，只看一个方向”。

例如

$$
f(x,y)=x^2y+y.
$$

先对 $x$ 求偏导：

$$
\frac{\partial f}{\partial x}=2xy.
$$

再对 $y$ 求偏导：

$$
\frac{\partial f}{\partial y}=x^2+1.
$$

在 $(x,y)=(2,3)$ 处，两个偏导数是

$$
\frac{\partial f}{\partial x}=12,
\qquad
\frac{\partial f}{\partial y}=5.
$$

把所有偏导数按变量顺序排成一个向量，就是梯度（gradient）：

$$
\nabla f(2,3)=\begin{bmatrix}12\\5\end{bmatrix}.
$$

梯度指向函数上升最快的方向；沿负梯度走，函数下降最快。训练时把 loss 当函数、把参数当变量，就是在这个意义上使用梯度。方向的具体约定见 [3.2](../course/ch03/3.2.md)。

## 向量函数的导数：雅可比矩阵

前面的函数输出一个数。softmax 不一样：输入是一个向量 $z$，输出也是一个向量 $p$。这种“向量进、向量出”的函数，导数不再是一个数，而是一张表。

设函数

<div class="math-scroll" markdown="1">

$$
f(x)=
\begin{bmatrix}
f_1(x_1,\dots,x_n)\\
\vdots\\
f_m(x_1,\dots,x_n)
\end{bmatrix},
\qquad
x=
\begin{bmatrix}
x_1\\
\vdots\\
x_n
\end{bmatrix}.
$$

</div>

它有 $n$ 个输入、$m$ 个输出。每个输出 $f_i$ 都可以对每个输入 $x_j$ 求偏导，把这些偏导排成 $m\times n$ 的矩阵，就是雅可比矩阵（Jacobian）：

<div class="math-scroll" markdown="1">

$$
J=
\begin{bmatrix}
\dfrac{\partial f_1}{\partial x_1}&\cdots&\dfrac{\partial f_1}{\partial x_n}\\
\vdots&\ddots&\vdots\\
\dfrac{\partial f_m}{\partial x_1}&\cdots&\dfrac{\partial f_m}{\partial x_n}
\end{bmatrix},
\qquad
J_{ij}=\frac{\partial f_i}{\partial x_j}.
$$

</div>

记法是“分子里的输出索引 $i$ 在行，分母里的输入索引 $j$ 在列”。所以：

- 第 $i$ 行是第 $i$ 个输出的梯度；
- 第 $j$ 列是“只改变第 $j$ 个输入时，所有输出分别怎么变”。

它和一元导数的关系是线性近似：

<div class="math-scroll" markdown="1">

$$
f(x+\Delta x)\approx f(x)+J\Delta x.
$$

</div>

一元函数里 $f(x+\Delta x)\approx f(x)+f'(x)\Delta x$；到了多变量，$f'(x)$ 变成了矩阵 $J$，乘法代替了数乘。

如果输出只有一个数（$m=1$），$J$ 只有一行，就是梯度的转置：

<div class="math-scroll" markdown="1">

$$
J=
\begin{bmatrix}
\dfrac{\partial f}{\partial x_1}&\cdots&\dfrac{\partial f}{\partial x_n}
\end{bmatrix}.
$$

</div>

例如

<div class="math-scroll" markdown="1">

$$
f(x,y)=
\begin{bmatrix}
x^2y\\
\sin x
\end{bmatrix},
$$

</div>

它的雅可比是

<div class="math-scroll" markdown="1">

$$
J=
\begin{bmatrix}
2xy & x^2\\
\cos x & 0
\end{bmatrix}.
$$

</div>

第一行是第一个输出对 $(x,y)$ 的梯度，第二行是第二个输出的梯度。

softmax 就是一个 $V$ 进、$V$ 出的函数。3.7 推出的

<div class="math-scroll" markdown="1">

$$
J_{ij}=\frac{\partial p_i}{\partial z_j}
=p_i(\delta_{ij}-p_j)
$$

</div>

就是它的雅可比矩阵，矩阵形式是

<div class="math-scroll" markdown="1">

$$
J=\operatorname{diag}(p)-pp^{\mathsf T}.
$$

</div>

它是一个 $V\times V$ 的矩阵。实际训练时不会真的构造这个矩阵：交叉熵把上游梯度压成一个向量，代进 $J$ 后正好化简成 $p-\operatorname{onehot}(y)$。雅可比矩阵在这里的作用是解释“为什么所有 logits 都会收到梯度”，而不是要求把 $V^2$ 个数都算出来。

链式法则也可以写成雅可比矩阵相乘。若 $h(x)=g(f(x))$，则

<div class="math-scroll" markdown="1">

$$
J_h=J_gJ_f.
$$

</div>

对一个标量 loss $L$，最后要的是梯度向量，可以只算“上游梯度 × 雅可比”的向量—雅可比乘积，不必显式保存整个矩阵。这就是反向传播在实现上节省内存的原因。

## 微分：线性近似

导数描述“变化率”，微分描述“变化量”。对一元函数，微分写成

$$
df=f'(x)\,dx.
$$

这里的 $dx$ 是自变量的一个小变化，$df$ 是函数变化的一阶近似。例如 $f(x)=x^2$ 在 $x=3$ 处，取 $dx=0.1$：

$$
df=2x\,dx=6\cdot0.1=0.6.
$$

实际变化是

$$
(3.1)^2-3^2=9.61-9=0.61,
$$

和 $0.6$ 相差 $0.01$，这是二阶小量。$dx$ 越小，线性近似越准。

多变量时，总微分把每个方向的贡献相加：

$$
df=\frac{\partial f}{\partial x}dx+\frac{\partial f}{\partial y}dy.
$$

这也是“梯度与自变量的变化做内积”的连续版本：每个方向的变化乘上那个方向的偏导，再加起来。

## 链式法则

一元复合函数：

$$
L=f(u),\qquad u=g(x).
$$

如果 $L$ 通过 $u$ 依赖 $x$，则

$$
\frac{dL}{dx}=\frac{dL}{du}\frac{du}{dx}.
$$

例如 $L=(2x+1)^2$。令 $u=2x+1$，则 $L=u^2$：

$$
\frac{dL}{du}=2u,\qquad \frac{du}{dx}=2,
$$

所以

$$
\frac{dL}{dx}=2u\cdot2=4(2x+1).
$$

在 $x=1$ 处，导数是 $12$。

多变量复合函数要把所有路径加起来。设 $L(x(t),y(t))$，则

$$
\frac{dL}{dt}
=\frac{\partial L}{\partial x}\frac{dx}{dt}
+\frac{\partial L}{\partial y}\frac{dy}{dt}.
$$

取 $L=x^2y+y$、$x(t)=t$、$y(t)=t^2$，在 $t=1$ 处：

$$
\frac{\partial L}{\partial x}=2xy=2,\qquad \frac{dx}{dt}=1,
$$

$$
\frac{\partial L}{\partial y}=x^2+1=2,\qquad \frac{dy}{dt}=2t=2,
$$

所以

$$
\frac{dL}{dt}=2\cdot1+2\cdot2=6.
$$

也可以先把 $L=t^4+t^2$ 代入，再求导得到 $4t^3+2t=6$，两种算法一致。链式法则的价值在于：不必先展开整条复合式，只要沿每条依赖路径把局部导数相乘，再把路径贡献相加。

## 矩阵与张量梯度记号

本书把标量 loss 记作 $L$。对矩阵 $X$ 的梯度

$$
\frac{\partial L}{\partial X}
$$

是一个和 $X$ 同形状的矩阵，它的第 $(i,j)$ 个元素是 $\partial L/\partial X_{i,j}$。为了书写方便，正文把 $\partial L/\partial X$ 简写成 $dX$；$dW$、$dY$、$db$ 同理。这个 $d$ 不是“$Y$ 对 $X$ 的普通导数”，而是“标量 $L$ 对这个量的梯度”的简写。详细约定见 [3.2 的数学补充](../course/ch03/3.2.md)。

矩阵链式法则可以按元素理解。若 $Y=XW$，并且已知上游梯度 $dY=\partial L/\partial Y$，则

$$
dX=dY\,W^\top,
\qquad
dW=X^\top dY.
$$

形状检查：

|量|形状|检查|
|---|---|---|
|$X$|`[B, K]`|输入|
|$W$|`[K, N]`|权重|
|$dY$|`[B, N]`|上游梯度|
|$dX=dY W^\top$|`[B, K]`|和 $X$ 相同|
|$dW=X^\top dY$|`[K, N]`|和 $W$ 相同|

如果 $X$ 还带有批次和序列维，例如 `[B,T,K]`，就把前导位置展平成行，按同样的公式算，最后 reshape 回原形状。第 [3.4](../course/ch03/3.4.md) 节用具体数字推导过这件事。

对偏置，若每个位置都加上同一个 $b$，则

$$
db=\sum_{\text{所有位置}}dY_{\text{位置}}.
$$

求和还是取平均，取决于 loss 是对所有位置求和还是取平均；一定要和 loss 的定义一致。

## 有限差分

导数是极限，但代码里可以用一个很小的 $h$ 近似：

$$
f'(x)\approx\frac{f(x+h)-f(x-h)}{2h}.
$$

这叫中心差分（central difference），误差通常是 $O(h^2)$。本书用它检查手写梯度，不把它当训练算法；具体实现和数值实验见 [3.2](../course/ch03/3.2.md)。

## 常见错误

- 把偏导当成全导数：对 $f(x,y)$ 求 $\partial f/\partial x$ 时，$y$ 必须固定；如果 $y$ 也随 $x$ 变，就要把 $dy/dx$ 的路径加进来。
- 链式法则漏路径：一个中间量通过多条路径影响 loss 时，要把所有路径的乘积相加。
- 形状不检查：$dY W^\top$ 和 $W^\top dY$ 形状不同，后者通常不能和 $X$ 对齐。
- 归约维写错：`db` 是对所有前导位置求和，不是只对一个位置求和。
- 把 $dX$ 读成“$Y$ 对 $X$ 的导数”：本书的 $dX$ 始终是 $\partial L/\partial X$ 的简写。
- 用有限差分训练：它每次都要扰动一个元素，成本高，而且只是检查；训练用解析梯度。

## 自查

- $f(x)=x^3$ 在 $x=2$ 处的导数是多少？
- $f(x,y)=x^2y+y$ 在 $(2,3)$ 处的梯度是什么？沿哪个方向函数下降最快？
- $L=(2x+1)^2$ 在 $x=1$ 处的导数是多少？用链式法则写一遍。
- $Y=XW$ 中 $X$ 的形状是 `[4,3]`、$W$ 的形状是 `[3,5]`，$dX$ 和 $dW$ 的形状分别是什么？
- 为什么 $dX$ 不能简单理解成“$Y$ 对 $X$ 的导数”？
