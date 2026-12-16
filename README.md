# 从 y = kx + b 到 Transformer

一套用 three.js 做的神经网络交互课。从最简单的 y = kx + b 出发，每一层只加一个新零件，到第 5 层就是 Transformer。每一页都能拖滑块、单步训练，公式、代码和 3D 画面同时变化。

在线看：https://wuliubao.github.io/kxb-to-transformer/

## 目录

| 层 | 页面 | 这一层加了什么 |
| --- | --- | --- |
| 第0层 | [y = kx + b](https://wuliubao.github.io/kxb-to-transformer/layer0-line.html) | 一个数进、一个数出：残差、均方误差、梯度下降、损失碗 |
| 第1层 | [加权求和与点积](https://wuliubao.github.io/kxb-to-transformer/layer1-dot.html) | 输入变成多个：w₁x₁ + w₂x₂ + b，写成向量点积 |
| 第2层 | [感知机和神经元](https://wuliubao.github.io/kxb-to-transformer/layer2-perceptron.html) | 加一个开关（激活函数），从预测一个数变成做判断 |
| 第3层 | [矩阵 Wx + b](https://wuliubao.github.io/kxb-to-transformer/layer3-matrix.html) | 几个神经元并排就是矩阵乘法，一层 = 一次空间变换 |
| 第4层 | [多层网络](https://wuliubao.github.io/kxb-to-transformer/layer4-mlp.html) | 线性变换和 ReLU 交替，把空间折起来解开 XOR；反向传播 |
| 第5层 | [Transformer](https://wuliubao.github.io/kxb-to-transformer/layer5-transformer.html) | 8 首唐诗训练的迷你 GPT 在浏览器里真实运行 |
| 汇总层 | [Transformer 数据流动](https://wuliubao.github.io/kxb-to-transformer/summary.html) | 全部零件一次摊开，每个都标出在哪一层学过 |

完整的教学方案在 [docs/plan.md](docs/plan.md)。

## 组件库 nnviz

七个页面共用的样式和 3D 组件都在 [nnviz/](nnviz/) 目录：星空背景、方块墙、磨砂立方体、发光连线、飞行粒子、分步讲解、公式和代码面板。[组件样例](https://wuliubao.github.io/kxb-to-transformer/nnviz/gallery.html)把每个组件演示一遍，用法见 [nnviz/README.md](nnviz/README.md)，参数见 [nnviz/API.md](nnviz/API.md)。

其他项目可以直接引用。地址里 `@` 后面是 v1.1.0 这一版的提交编号，写死了版本，以后仓库更新也不会影响已经做好的页面；想一直用最新版，把它换成 `@main`：

```html
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/wuliubao/kxb-to-transformer@f9d79d5f8c09d307cb38ce770f49cf8720ad1b7f/nnviz/nnviz.css">
<script src="https://cdn.jsdelivr.net/gh/wuliubao/kxb-to-transformer@f9d79d5f8c09d307cb38ce770f49cf8720ad1b7f/nnviz/nnviz.js"></script>
```

nnviz.js 要在 three.js r128 和 OrbitControls 之后加载。

## 本地运行

不需要构建。每个页面是一个 HTML 文件，共用 `nnviz/` 里的组件库。在仓库目录里起一个静态服务器：

```bash
python3 -m http.server 8000
```

然后打开 http://localhost:8000 。第5层要读取 `weights.json`，直接双击 HTML 文件打开时浏览器会拦下这个读取，所以要通过服务器访问；其他页面双击也能看。页面会从 CDN 加载 three.js r128、KaTeX 0.16.9 和 Google 字体，需要联网。

## 第5层的模型

字符级的小 GPT：2 个块，每个字的向量 16 维，2 个注意力头，前馈层 64 个 ReLU，上下文 16 个字，共 10,720 个参数。训练数据是 8 首五言绝句（静夜思、春晓、登鹳雀楼、相思、鹿柴、江雪、悯农、寻隐者不遇）。

`weights.json` 由 `train/` 里的脚本生成，用 NumPy 和 autograd 手写训练（Adam，1200 步），随机种子固定：

```bash
pip install numpy autograd
cd train
python train.py && python ranges.py
mv weights.json ..
```

页面里的前向计算和 `train.py` 完全对应，例如「床前明月光，疑是地上」后面接「霜」的概率是 99.54%。
