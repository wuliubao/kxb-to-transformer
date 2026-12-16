# 神经网络可视化教学方案：从 y=kx+b 到 Transformer

Dec 11, 2026 · @刘宝

## 总纲：AI 是高维空间里的复合函数

整套方案只讲一件事：从 y = kx + b 出发，每一层只加一个新零件，加到第 5 层就是 Transformer。学完的人应该能说出：大模型就是一个参数极多的函数 y = f(x; θ)，由矩阵乘法和少数几个非线性函数一层层复合而成；“学习”就是用梯度下降去拧 θ 这些旋钮。

三条线在每一层同步推进：

- **数学线**：同一个“加权求和”不断换写法——标量 → 多项罗列 → 求和符号 → 向量 → 矩阵 → 复合函数。每次升级记号的动机都是“上一种写法写不下了”。
- **代码线**：始终维护同一个 forward 函数，每升一层只改一两行，学生用 diff 就能看到新零件是哪一行。
- **可视化线**：每层一个 Three.js 场景。拖动滑块时，公式里的数字、代码里的变量、3D 画面三处同时变。

后面的层会反复用到前面的零件，Transformer 里没有真正的新零件。全程埋三处“回扣”：

1. 第 1 层的点积 w·x，在第 5 层变成注意力里衡量相似度的 QKᵀ。
2. 第 2 层的 sigmoid（把一个数压到 0\~1），在第 5 层推广成 softmax（把一排数变成概率）。
3. 第 4 层的多层网络，在第 5 层原样出现，名字叫 FFN。

> 图：AI 是一层套一层的复合函数：每层只加一个新零件 (神经网络的套娃结构 · 6 层)（交互图只在 Claude 文档版里，Markdown 版没有导出）

从里往外读：最里面的 y = kx + b 一路被包进更大的结构；把最外层的 Transformer 拆开，每个零件都能在里面某一层找到。

## 已做好的页面

第0到第5层和汇总层都已做成可交互页面，每页底部能跳到上一层和下一层，Transformer 页上的每个零件都能点回它所在的那一层。下表列出各页和本方案不同的地方。

| 层 | 页面 | 和方案不同的地方 |
| --- | --- | --- |
| 第0层 | [y = kx + b](https://wuliubao.github.io/kxb-to-transformer/layer0-line.html) | 按方案做完：散点、残差方块、损失碗、学习率分区 |
| 第1层 | [从 kx 到 w·x](https://wuliubao.github.io/kxb-to-transformer/layer1-dot.html) | 高维只做了切片和色块，PCA 投影放到第 5 层 |
| 第2层 | [感知机和神经元](https://wuliubao.github.io/kxb-to-transformer/layer2-perceptron.html) | 名字改为“感知机和神经元”：前半讲感知机，后半换成 sigmoid |
| 第3层 | [矩阵 Wx + b](https://wuliubao.github.io/kxb-to-transformer/layer3-matrix.html) | 加了“学一个变换”（外积梯度）和输出维度 m 的切换 |
| 第4层 | [多层网络](https://wuliubao.github.io/kxb-to-transformer/layer4-mlp.html) | 网络用 2→3→1；先看训练好的权重，再从头训练；PyTorch 对照还没做 |
| 第5层 | [Transformer](https://wuliubao.github.io/kxb-to-transformer/layer5-transformer.html) | 按方案做：8 首唐诗训练的小模型（2 个块、d = 16、1 万个参数），有嵌入空间、注意力连线、残差流、逐字生成和训练回放；训练用 NumPy + autograd，没用 PyTorch |
| 汇总层 | [Transformer 数据流动](https://wuliubao.github.io/kxb-to-transformer/summary.html) | 方案外新增：随机权重的完整数据流，13 步，每个零件标出在哪一层学过 |

## 第0层：y = kx + b——一个神经元的雏形

这一层建立两个概念：模型是“带旋钮的函数”，学习是“自动拧旋钮”。只有 2 个参数，损失函数能完整画成 3D 曲面，这是整套课里唯一能看全参数空间的一层，要用足。

**数学**

模型与损失（均方误差）：

```latex
\hat{y} = kx + b,\qquad L(k,b) = \frac{1}{N}\sum_{i=1}^{N}\left(kx_i + b - y_i\right)^2
```

梯度与更新规则：

```latex
\frac{\partial L}{\partial k} = \frac{2}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)\,x_i,\qquad \frac{\partial L}{\partial b} = \frac{2}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)
```

```latex
k \leftarrow k - \eta\,\frac{\partial L}{\partial k},\qquad b \leftarrow b - \eta\,\frac{\partial L}{\partial b}
```

学习率 η 和偏导在这里第一次出现，只需讲到“斜率告诉你往哪边拧、拧多少”。

**代码**

```python
import numpy as np

def forward(x, k, b):
    return k * x + b                      # 第0层：整个模型就这一行

x = np.random.rand(50) * 10
y = 2.5 * x + 1 + np.random.randn(50)    # 真实规律 k=2.5, b=1，加噪声

k, b, lr = 0.0, 0.0, 0.01
for step in range(1000):
    err = forward(x, k, b) - y
    k -= lr * 2 * np.mean(err * x)
    b -= lr * 2 * np.mean(err)
```

**可视化（双视图联动）**

- 左：数据空间。散点 + 直线，两个滑块拖 k 和 b。每个点到直线画一条竖直残差线，残差平方画成小方块——损失就是这些方块的总面积。
- 右：参数空间。横轴 k、纵轴 b、高度 L 的 3D 碗形曲面。左边每拖一次滑块，碗上就标出当前位置；点“训练”，小球沿最陡方向滚到碗底，左边的直线同时转到最佳位置。
- 学习率滑块：η 太大小球在碗壁来回弹甚至飞出，太小几乎不动，让学生亲手调出“发散”。

**本层要点**：一条直线就是参数空间里的一个点 (k, b)；训练就是这个点在损失曲面上下坡。

## 第1层：多参数罗列——从 w₁x₁ + w₂x₂ + … 到向量点积

输入从 1 个变成多个，旋钮跟着变多。这是数学记号的第一次升级：先硬写罗列，写到写不下，再引出求和符号和向量。

**数学（记号三连跳）**

两个输入时还能罗列：

```latex
\hat{y} = w_1x_1 + w_2x_2 + b
```

n 个输入时用求和符号：

```latex
\hat{y} = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b = \sum_{j=1}^{n} w_j x_j + b
```

再收成向量点积——“加权求和”就是“点积”：

```latex
\hat{y} = \mathbf{w}^\top\mathbf{x} + b,\qquad \mathbf{w} = (w_1,\dots,w_n)^\top,\quad \mathbf{x} = (x_1,\dots,x_n)^\top
```

偏置吸收技巧：令 x₀ = 1、w₀ = b，式子变成纯点积 ŷ = w̃ᵀx̃，为第 3 层的矩阵写法铺路。梯度也同步升级，形式和第 0 层完全一样，只是 x 变成了向量：

```latex
\nabla_{\mathbf{w}} L = \frac{2}{N}\sum_{i=1}^{N}(\hat{y}_i - y_i)\,\mathbf{x}_i
```

**代码**（forward 只改一行）

```python
def forward(x, w, b):
    return np.dot(w, x) + b    # 第1层：k * x 变成 w · x
```

先让学生用 for 循环写加权求和，再改成 np.dot，体会“向量化”。

**可视化**

- n = 2：3D 场景里一张平面 ŷ = w₁x₁ + w₂x₂ + b 拟合一团散点，三个滑块分别控制两个倾斜方向和整体高度。
- 点积的几何意义：两个箭头 w 和 x，x 在 w 方向上的投影长度乘以 |w| 就是点积，拖动箭头看数值变化。这个画面第 5 层还会再用。
- 高维怎么看：在这里第一次正面回答“超过 3 维画不出来怎么办”，给出全课通用的三种手法——切片（固定其他维度）、投影（PCA 降到 3 维）、把向量画成一排色块（热力条）。

**本层要点**：输入再多，核心操作只有“加权求和”，也就是点积。

## 第2层：感知机和神经元——线性函数加一个“开关”

在加权求和外面套一个激活函数，模型就从“预测一个数”变成“做一个判断”。这是非线性第一次出现，也是“复合”第一次出场：f(x) = σ(g(x))。

**数学**

```latex
\hat{y} = \operatorname{step}(\mathbf{w}^\top\mathbf{x} + b),\qquad \operatorname{step}(z) = \begin{cases}1 & z \ge 0\\ 0 & z < 0\end{cases}
```

几何意义：wᵀx + b = 0 是一张超平面（2 维里是直线，3 维里是平面），w 是它的法向量，把空间一刀切成两半。点到边界的有符号距离：

```latex
d(\mathbf{x}) = \frac{\mathbf{w}^\top\mathbf{x} + b}{\lVert \mathbf{w} \rVert}
```

感知机学习规则（标签取 ±1，分错才更新）：

```latex
\text{if } y_i(\mathbf{w}^\top\mathbf{x}_i + b) \le 0:\qquad \mathbf{w} \leftarrow \mathbf{w} + \eta\,y_i\mathbf{x}_i,\quad b \leftarrow b + \eta\,y_i
```

阶跃函数不可导，换成光滑的 sigmoid，就能重新用第 0 层的梯度下降（这就是逻辑回归）：

```latex
\sigma(z) = \frac{1}{1 + e^{-z}}
```

**代码**

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def forward(x, w, b):
    return sigmoid(np.dot(w, x) + b)   # 第2层：外面多套一个 sigmoid
```

**可视化**

- 2D 分类：两色散点 + 决策直线 + 法向量箭头 w。拖动箭头，直线跟着转；开启训练，每分错一个点，那个点闪一下，直线朝它挪一步。
- 3D 抬升：把 z = w₁x₁ + w₂x₂ + b 画成一张斜平面，再压进 sigmoid 变成 S 形曲面，它与高度 0.5 的水平面相交的那条线就是决策边界——让学生看到“线性 + 弯折”长什么样。
- XOR 失败：四个点摆成异或，直线怎么转都分不开，训练一直震荡。本层以这个失败收尾，留下悬念：一刀切不开，就得先把空间变个形。

**本层要点**：神经元 = 点积 + 激活函数；单个神经元只能用一刀超平面做分类。

## 第3层：矩阵表示——一层神经元就是 Wx + b

把多个神经元并排，各自算一个点积。逐个写出来是一个方程组，把系数排成一张表就是矩阵。这是数学记号的第二次升级，也是“空间变换”视角的起点。

**数学（从方程组到矩阵）**

3 个神经元、2 个输入，先罗列：

```latex
\begin{aligned}
h_1 &= w_{11}x_1 + w_{12}x_2 + b_1\\
h_2 &= w_{21}x_1 + w_{22}x_2 + b_2\\
h_3 &= w_{31}x_1 + w_{32}x_2 + b_3
\end{aligned}
```

系数收进矩阵，每一行就是一个神经元的 wᵀ：

```latex
\begin{pmatrix}h_1\\h_2\\h_3\end{pmatrix} = \begin{pmatrix}w_{11}&w_{12}\\w_{21}&w_{22}\\w_{31}&w_{32}\end{pmatrix}\begin{pmatrix}x_1\\x_2\end{pmatrix} + \begin{pmatrix}b_1\\b_2\\b_3\end{pmatrix}
\quad\Longrightarrow\quad \mathbf{h} = W\mathbf{x} + \mathbf{b},\quad W \in \mathbb{R}^{m\times n}
```

两种读法都要讲：

- 按行读：每一行和 x 做点积，即每个神经元各算一个分数（第 1 层的视角）。
- 按列读：用 x 的各分量去加权 W 的各列，即把输入空间整体搬到另一个空间（线性代数的视角）。第 j 列就是基向量 eⱼ 被送到的位置。

矩阵形状就是维度变换：W 是 m×n，就把 n 维空间送进 m 维空间；m > n 是升维，m < n 是压缩。一次喂一批样本时：

```latex
H = XW^\top + \mathbf{1}\mathbf{b}^\top,\qquad X \in \mathbb{R}^{N\times n},\quad H \in \mathbb{R}^{N\times m}
```

一层也能自己学一个变换：给每个输入一个目标位置 t，梯度还是“误差 × 输入”，只是误差和输入都成了向量，乘出来是外积：

```latex
\frac{\partial L}{\partial W} = \frac{2}{N}\sum_{i=1}^{N}\mathbf{e}_i\,\mathbf{x}_i^\top = \frac{2}{N}E^\top X,\qquad \mathbf{e}_i = W\mathbf{x}_i + \mathbf{b} - \mathbf{t}_i
```

第 4 层的反向传播里，每一层的 ∂L/∂W 都是这个形状。

**代码**

```python
def forward(x, W, b):
    return W @ x + b     # 第3层：向量 w 变成矩阵 W，一行算完一整层
```

配一个练习：先用两层 for 循环实现矩阵乘法，再和 W @ x 对比结果与速度。

**可视化**

- 网格变形（本层主场景）：2D/3D 坐标网格加散点，4 个（或 9 个）滑块对应矩阵元素。拖滑块时整张网格被旋转、拉伸、剪切；高亮两个基向量箭头，它们的落点就是 W 的两列。
- 行列双视图：同一个 W，左边画成“3 个神经元各一条决策线”，右边画成“2 维平面被送进 3 维空间”，切换按钮让两种读法对上。
- 形状切换：输出维度 m 在 1、2、3 之间切换。m = 1 时整个平面压成一条数轴，数轴上的位置就是第 2 层的打分 z；m = 3 时平面被抬进三维。
- 学一个变换：给每个点一个目标框，训练时整张网格又转又抬，点一个个落进框里，梯度用上面的外积。
- 结尾预告：线性变换只能把直线变成直线、网格线保持平行，单靠 W 还是解不了 XOR。

**本层要点**：一层网络 = 一次空间变换；矩阵的形状决定从几维到几维。

## 第4层：多层神经网络——复合函数把空间折起来

把第 3 层的线性变换和第 2 层的激活函数交替叠起来，就是多层网络。本层揭示全课的核心命题：神经网络就是复合函数，非线性激活负责“折叠”空间，训练靠链式法则。

**数学**

三层网络写成嵌套：

```latex
\mathbf{h}_1 = \sigma(W_1\mathbf{x} + \mathbf{b}_1),\quad \mathbf{h}_2 = \sigma(W_2\mathbf{h}_1 + \mathbf{b}_2),\quad \hat{\mathbf{y}} = W_3\mathbf{h}_2 + \mathbf{b}_3
```

```latex
\hat{\mathbf{y}} = f_3(f_2(f_1(\mathbf{x}))) = (f_3 \circ f_2 \circ f_1)(\mathbf{x})
```

为什么必须有激活函数：去掉 σ，多层会塌缩成一层，叠多少层都等于一个 Wx + b：

```latex
W_3(W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2) + \mathbf{b}_3 = \underbrace{W_3W_2W_1}_{W'}\mathbf{x} + \mathbf{b}'
```

ReLU 拼曲线（万能逼近的直观版）：一维时，一组 ReLU 的加权和是一条折线，折点够多就能逼近任意连续曲线：

```latex
\operatorname{ReLU}(z) = \max(0, z),\qquad f(x) \approx \sum_{j=1}^{m} c_j\,\operatorname{ReLU}(w_jx + b_j)
```

反向传播就是复合函数求导的链式法则：

```latex
\frac{\partial L}{\partial W_1} = \frac{\partial L}{\partial \hat{\mathbf{y}}}\cdot\frac{\partial \hat{\mathbf{y}}}{\partial \mathbf{h}_2}\cdot\frac{\partial \mathbf{h}_2}{\partial \mathbf{h}_1}\cdot\frac{\partial \mathbf{h}_1}{\partial W_1}
```

写成矩阵形式（zₗ 是第 l 层激活前的值，aₗ 是激活后的值，⊙ 是逐元素相乘）：

```latex
\boldsymbol{\delta}_l = \left(W_{l+1}^\top\boldsymbol{\delta}_{l+1}\right)\odot\sigma'(\mathbf{z}_l),\qquad \frac{\partial L}{\partial W_l} = \boldsymbol{\delta}_l\,\mathbf{a}_{l-1}^\top
```

**代码**

```python
def relu(z):
    return np.maximum(0, z)

def forward(x, layers):
    for W, b in layers[:-1]:
        x = relu(W @ x + b)     # 第4层：把第3层放进循环，中间夹 ReLU
    W, b = layers[-1]
    return W @ x + b
```

先用 NumPy 手写一遍前向 + 反向（约 40 行），再给出等价的 PyTorch 版本，让学生核对 loss.backward() 算出的梯度和自己手算的是否一致。

**可视化**

- 空间折叠（本层主场景）：XOR 或双螺旋数据，一个 2→3→1 的小网络，隐藏层正好 3 维，可以直接在 3D 里画。“第几层”滑块从 0 拖到 3，散点随每一层的 Wx + b 和 ReLU 被拉伸、折叠，最后两类点落到一张平面两侧——第 2 层分不开的 XOR 在这里分开了。
- ReLU 拼曲线：一维目标曲线（如 sin x），逐个添加 ReLU 单元，每个单元画成一条折线，它们的和逐渐贴近目标。
- 计算图与反向传播：网络画成节点 + 连线。前向时数值从左往右流，连线粗细表示权重大小；反向时梯度从右往左流，亮度表示梯度大小，每个节点旁显示链式法则里对应的那一项。
- 拿掉 ReLU：同一组权重去掉激活函数，隐藏空间不再折叠，分界线变回直线，12 个点错分 9 个——两层塌成了一层。
- 多试几个起点：随机起点大约 3/4 能学会，其余卡在局部最低点，说明多层网络的损失面不再是一个碗。

**本层要点**：网络 = 线性变换与非线性折叠的交替复合；训练 = 用链式法则把误差一路传回每个旋钮。

## 第5层：Transformer——全部旧零件的大规模复合

Transformer 没有引入真正的新数学：嵌入是矩阵乘法，注意力是点积 + softmax，FFN 就是第 4 层的网络，残差是加法。整个模型是 N 个结构相同的块复合起来，把一串 token 映射成“下一个 token 的概率分布”。

**数学**

① 嵌入：每个 token 查表变成 d 维向量。查表等价于 one-hot 向量乘嵌入矩阵（第 3 层的 Wx），再加位置编码：

```latex
X = \operatorname{onehot}(t)\,E + P,\qquad E \in \mathbb{R}^{V\times d},\quad X \in \mathbb{R}^{T\times d}
```

② 自注意力：三次矩阵乘法得到 Q、K、V。QKᵀ 是所有 token 两两之间的点积（第 1 层的点积，这里当相似度用）；softmax 是第 2 层 sigmoid 的多分类版，把每一行变成和为 1 的权重：

```latex
Q = XW_Q,\quad K = XW_K,\quad V = XW_V
```

```latex
\operatorname{Attention}(X) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,\qquad \operatorname{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
```

除以 √dₖ 是因为维度越高点积的方差越大，不缩放的话 softmax 会过于尖锐。多头注意力 = 并行做 h 份，拼接后再乘 W\_O。

③ FFN：每个 token 单独过一个两层网络，就是第 4 层（GPT 系列用更平滑的 GELU 代替 ReLU）：

```latex
\operatorname{FFN}(\mathbf{x}) = W_2\,\operatorname{ReLU}(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2
```

④ 残差 + 层归一化，组成一个块：

```latex
X' = X + \operatorname{MHA}(\operatorname{LN}(X)),\qquad X'' = X' + \operatorname{FFN}(\operatorname{LN}(X'))
```

⑤ 整个模型：N 个块的复合，最后乘回词表矩阵得到每个词的分数：

```latex
\mathbf{p} = \operatorname{softmax}\big(\operatorname{LN}(\mathrm{Block}_N \circ \cdots \circ \mathrm{Block}_1(X))\,W_U\big)
```

规模感：GPT-2 small 约 1.24 亿参数（12 个块，d = 768），GPT-3 约 1750 亿参数（96 个块，d = 12288）。式子没变，变的只是 d、N 和参数个数。

**代码**（注意这里换成了行向量写法 X @ W，每行一个 token，对应第 3 层的批量公式 H = XWᵀ）

```python
def softmax(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def layer_norm(X, eps=1e-5):          # 简化版，省略可学习的缩放和平移
    return (X - X.mean(-1, keepdims=True)) / np.sqrt(X.var(-1, keepdims=True) + eps)

def attention(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    scores = Q @ K.T / np.sqrt(K.shape[-1])      # 两两点积 = 相似度
    mask = np.triu(np.ones_like(scores), k=1)    # 只能看前面的 token
    scores = np.where(mask == 1, -1e9, scores)
    return softmax(scores) @ V

def mlp(X, W1, b1, W2, b2):           # 就是第4层的网络
    return relu(X @ W1 + b1) @ W2 + b2

def block(X, p):
    X = X + attention(layer_norm(X), p.Wq, p.Wk, p.Wv) @ p.Wo
    X = X + mlp(layer_norm(X), p.W1, p.b1, p.W2, p.b2)
    return X

def forward(tokens, m):
    X = m.E[tokens] + m.P[:len(tokens)]          # 嵌入 + 位置
    for p in m.blocks:
        X = block(X, p)                          # 第5层：把整个块放进循环
    return softmax(layer_norm(X) @ m.W_U)        # 每个位置对下一个词的概率
```

配套做法：用 PyTorch 训练一个极小的字符级模型（2 个块、d = 16，在一小段文本上训练），导出权重 JSON，在浏览器里用同一套前向代码运行，保证画面展示的是真实模型而不是假数据。

**可视化**

- 数据流（放在汇总层页面）：一句话变成一面面方块墙，分 13 步流过嵌入、注意力、前馈网络，最后给出下一个字的概率；连线和粒子是每对格子之间的真实贡献，每一步配 Python 代码。
- 嵌入空间：词表里每个 token 是 3D 空间里的一个点（d 维用 PCA 投到 3 维，画面上标注“投影”），意思相近的词聚在一起。
- 注意力连线：输入一句话，token 排成一行。鼠标悬停某个 token，它到前面每个 token 拉一条弧线，粗细 = 注意力权重；旁边同步显示 QKᵀ 热力图和 softmax 之后的那一行。
- 残差流（本层主场景）：某个 token 的向量画成一支箭头，每经过一个注意力或 FFN，就在箭头末端加一个小位移，箭头一路走过 N 个块；最后箭头和词表里每个词向量做点积，变成下一个词的概率柱状图。
- 零件回扣面板：每个子模块旁标注“这是第几层学过的零件”，点击跳回那一层的场景。

**本层要点**：Transformer = 点积、softmax、矩阵乘法、多层网络、加法的复合；GPT 就是一个巨大的复合函数，输入 token 序列，输出下一个词的概率。

## 汇总层：Transformer 数据流动

汇总层是整套课的最后一页，不讲新零件，只把第 0 到第 5 层学过的零件一次摊开。一个随机权重的迷你 Transformer（1 个块、宽度 8、2 个头）把一句话的完整数据流分成 13 步：每个张量画成一面方块墙，每对格子之间的贡献画成连线，每一步配 Python 代码。

每一步都标出用到的零件在第几层学过，点一下就跳回那一层讲这个零件的那一步。

## 数学递进总表

同一个“加权求和”在六层里换了五次写法，每次升级都只因为上一种写法写不下了。前置数学只需高中函数与导数，线性代数在第 1、3 层按需引入，不单独开课。

| 层 | 写法 | 典型式子 | 新数学工具 | 参数个数（示例） |
| --- | --- | --- | --- | --- |
| 第0层 | 标量 | ŷ = kx + b | 偏导、梯度下降 | 2 |
| 第1层 | 罗列 → 求和 → 向量 | ŷ = Σ wⱼxⱼ + b = wᵀx + b | 求和符号、向量、点积、投影 | n + 1（28×28 图片：785） |
| 第2层 | 向量 + 激活函数 | ŷ = σ(wᵀx + b) | 超平面、法向量、sigmoid | n + 1 |
| 第3层 | 矩阵 | h = Wx + b | 矩阵乘法、线性变换、维度 | m(n + 1)（784→128：100,480） |
| 第4层 | 复合函数 | ŷ = f₃(f₂(f₁(x))) | 函数复合、链式法则 | 各层之和（784→128→64→10：109,386） |
| 第5层 | 批量矩阵 / 张量 | softmax(QKᵀ/√dₖ)V | softmax、批量矩阵乘法、归一化 | GPT-2 small 约 1.24 亿 |

## 可视化技术架构（Three.js）

全部交互场景用 Three.js 做，Blender 只用于片头动画或静态插图。原因是本方案的每个画面都要在学生拖滑块时实时重算（训练、前向传播、网格变形），Three.js 在浏览器里每帧都能算；Blender 产出的是渲染好的固定动画，适合演示，不适合让学生动手。

**统一页面：三栏联动**

每一层用同一套界面：左边是 3D 场景，右栏是分步讲解和公式（KaTeX 渲染，式中数字实时替换成当前值）。3D 场景下方是参数滑块、训练控制条和代码（高亮这一步对应的行，注释里显示当前数值），页面最底下是“三个小实验”和“零件去向”。三栏读写同一份状态，任何一处变化，另外两处同时刷新。

> 图：三栏只读写同一份状态，所以永远同步 (三栏联动架构 · 6 个模块)（交互图只在 Claude 文档版里，Markdown 版没有导出）

滑块只改状态中心，计算核心算完把结果写回状态；公式、代码、3D 三栏只订阅状态、从不互相调用，所以三处数字永远对得上。

**模块划分**

| 模块 | 职责 | 建议实现 |
| --- | --- | --- |
| 状态中心 | 保存参数 θ、数据集、训练步数、当前层 | 普通 JS 对象 + 订阅通知（或 Zustand 这类轻量库） |
| 计算核心 | 矩阵乘法、ReLU、sigmoid、softmax、前向与反向 | 手写 50\~100 行的小张量库；第 5 层可改用 TensorFlow.js 或 onnxruntime-web 跑导出的模型 |
| 公式栏 | 渲染公式，把符号替换成实时数值 | KaTeX |
| 代码栏 | 显示与公式对应的 Python 代码，按步高亮 | Prism.js 或只读 CodeMirror |
| 3D 场景 | 每层一个场景模块，统一实现 init / update(state) / dispose 三个接口 | Three.js + OrbitControls |
| 控制面板 | 滑块、按钮、学习率、单步训练 | lil-gui 或自写组件 |

**可复用的 3D 组件**（写一次，各层反复用）

| 组件 | 用在哪几层 |
| --- | --- |
| 坐标轴 + 网格 | 全部 |
| 散点云（按类别着色） | 第0\~4层 |
| 函数曲面：把 f(x, y) 采样成网格面 | 第0层损失碗、第1层拟合平面、第2层 S 形曲面 |
| 向量箭头 | 第1层点积、第2层法向量、第3层基向量、第5层残差流 |
| 网格变形：把一张网格逐点送进任意函数 | 第3层线性变换、第4层逐层折叠 |
| 网络图（节点 + 连线，粗细和亮度绑定数值） | 第4层计算图、第5层注意力连线 |
| 热力图 | 第1层向量色块、第5层注意力矩阵 |

“网格变形”是最值得先做好的组件：一层网络本身就是一个函数，所以第 3 层的线性变换和第 4 层的逐层折叠用的是同一段代码，只是换了送进去的函数。

**高维显示约定**：超过 3 维时，画面上一律注明当前用的是切片、PCA 投影还是色块。投影会丢信息，必须标出“投影”字样，避免学生以为看到的就是全貌。

## 课时安排与落地路线

建议 6 个单元、12 课时，每单元按“看画面 → 读公式 → 改代码”的顺序上。开发顺序与教学顺序一致：先把框架和第 0 层做成样板，后面每层只是在样板上加场景。

| 单元 | 内容 | 课时 | 主场景 | 学完能回答的问题 |
| --- | --- | --- | --- | --- |
| 第0层 | y = kx + b、损失、梯度下降 | 2 | 损失碗 + 滚动小球 | 训练到底在改什么？ |
| 第1层 | 多参数、求和符号、向量点积 | 2 | 3D 平面拟合、点积投影 | 为什么说加权求和就是点积？ |
| 第2层 | 感知机、sigmoid、XOR 失败 | 2 | 决策边界 + S 形曲面 | 一个神经元能做什么、不能做什么？ |
| 第3层 | 矩阵、线性变换 | 2 | 网格变形 | 一层网络对空间做了什么？ |
| 第4层 | 多层复合、ReLU、反向传播 | 2 | 空间逐层折叠 | 为什么需要激活函数？梯度怎么传回去？ |
| 第5层 | 嵌入、注意力、残差、整个模型 | 2 | 残差流 + 注意力连线 | 为什么说 GPT 也只是一个函数？ |

**开发路线**

1. 框架：三栏联动页面、状态中心、计算核心、滑块面板。验收标准：改一个滑块，公式数字、代码变量、3D 画面三处同时变。
2. 第0层样板：散点 + 直线 + 损失碗 + 梯度下降动画，用它定下配色、字号和交互手感，之后各层照着做。
3. 第1\~3层：集中做“函数曲面”“向量箭头”“网格变形”三个组件，三层共用。
4. 第4层：浏览器内实时训练小网络，做逐层折叠动画和计算图上的反向传播。
5. 第5层：用 PyTorch 训练极小的字符级 Transformer，导出权重 JSON，浏览器内跑前向，做残差流和注意力连线。

**待定问题**

- 受众是谁（中学生、大学生还是程序员）？这决定第 4 层的反向传播推到矩阵形式，还是只讲链式法则的直观。
- 代码栏已定为 Python（NumPy 写法最接近公式），3D 场景背后用 JS 实现同一套算法。
