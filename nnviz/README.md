# nnviz 组件库

「从 y = kx + b 到 Transformer」七个课程页面共用的组件：深色科幻风的 three.js 交互教学页。两个文件，不需要构建。

- `nnviz.js`：全局对象 `NV`。舞台、星空背景、方块墙、磨砂立方体、发光连线、飞行粒子、残差弧线、分步讲解控制、公式和代码面板。
- `nnviz.css`：配色令牌和整套版式（标题带、舞台、步骤条、控制区、讲解面板、代码面板、底部色带）。
- `gallery.html`：组件样例，一次矩阵乘法加一步梯度下降，8 个步骤用到全部组件。在线看：https://wuliubao.github.io/kxb-to-transformer/nnviz/gallery.html
- `API.md`：每个函数的参数。

## 引用

先加载 three.js r128 和 OrbitControls（公式要 KaTeX 0.16.9），再加载 nnviz：

```html
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/wuliubao/kxb-to-transformer@f9d79d5f8c09d307cb38ce770f49cf8720ad1b7f/nnviz/nnviz.css">

<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script src="https://cdn.jsdelivr.net/gh/wuliubao/kxb-to-transformer@f9d79d5f8c09d307cb38ce770f49cf8720ad1b7f/nnviz/nnviz.js"></script>
```

地址里 `@` 后面是 v1.1.0 这一版的提交编号，写死了版本，以后组件库更新也不会影响已经做好的页面；想一直用最新版，把它换成 `@main`。也可以用 GitHub Pages 上的最新版：`https://wuliubao.github.io/kxb-to-transformer/nnviz/nnviz.js`。

claude.ai 上发布的页面只能从 cdnjs 和 jsDelivr 的 npm 路径加载脚本，加载不了上面这两个地址。那里要把 `nnviz.js`、`nnviz.css` 作为页面的附带文件一起发布，或者直接内联进页面。

## 最小例子

```js
const S = NV.stage(document.querySelector('.stage'));                 // 舞台
const X = NV.wall(S, {id:'X', x:-2, y:0, rows:4, cols:3, label:'X'}); // 方块墙
const Y = NV.wall(S, {id:'Y', x: 2, y:0, rows:4, cols:1, label:'ŷ'});
X.set([[1,-.5,2],[0,1,-1],[.3,.2,.1],[-2,1,0]]);
Y.set([[1.2],[-0.4],[0.5],[-1.1]]);
const pairs = []; for (let r=0;r<4;r++) for (let k=0;k<3;k++) pairs.push([r,k,r,0]);
const L = NV.links(S, {from:X, to:Y, pairs});                         // 连线
NV.stars(S);                                                          // 星空
S.show('X'); S.show('Y', true, .9); L.spark();                        // X 先出现，粒子飞过去，Y 再长出来
S.fly(S.fitAll());
```

HTML 里需要一个 `<div class="stage"></div>`。完整的页面结构（步骤条、讲解面板、代码面板）照 `gallery.html` 写。

## 配色

| 颜色 | 意思 |
| --- | --- |
| 冰蓝 `#38BDF8` / 琥珀橙 `#F97316` | 正数 / 负数，越亮、越厚绝对值越大 |
| 冰白 `#F0F9FF` | 只有大小的量：平方、损失、概率 |
| 品红 `#F43F5E` / 电光紫 `#C084FC` | 反向梯度 |
| 青绿 `#34D399` | 参数更新、残差连接 |
| 薄荷绿 `#00F2A9` | 当前步骤、实时数值、链接 |

## 版本

- v1.1.0：七个课程页面改为引用本库；新增 `NV.starsFor`、`NV.starsSize`；`NV.code` 支持对齐方式、整行注释等选项。
- v1.0.0：从课程页面抽出的第一版。
