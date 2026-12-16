# nnviz.js API（v1.1）

加载顺序：`katex.min.js`（可选）→ `three.min.js`（r128）→ `OrbitControls.js` → `nnviz.js`。得到全局 `NV`。

## 工具

| 函数 | 说明 |
| --- | --- |
| `NV.palette` | 配色（十六进制数字）：`bg zero mask line pos neg posC negC ice fwd cP cN gP gN res acc e2` |
| `NV.colors()` | 同上，`THREE.Color` 版本（第一次调用时创建） |
| `NV.RM` | 用户是否开了"减少动画" |
| `NV.clock()` | 秒 |
| `NV.rng(seed)` | 可复现的随机数，返回 `() => [0,1)` |
| `NV.gauss(r)` | 标准正态 |
| `NV.esc(s)` | HTML 转义 |
| `NV.fmt(v, d=2)` | 数字格式化，负号用 `−` |
| `NV.tx(v, d)` | 数字写进 TeX（负数加花括号） |
| `NV.live(v, d)` | TeX 里的实时数值，薄荷绿 |
| `NV.sub(n)` | 数字转下标字符 ₁₂₃ |
| `NV.signColor(v, scale, out)` | 有正负的数 → 颜色 |
| `NV.magColor(v, scale, out)` | 只有大小的数 → 冰白亮度 |
| `NV.flowColor(w, mode)` | 连线、粒子颜色；mode：`fwd` `grad` `upd` |
| `NV.litMat()` / `NV.voxMat(alpha)` | 发光方块材质 / 磨砂半透明材质 |
| `NV.softTex(mid, size)` | 柔和圆形光点贴图 |

## `NV.stage(el, opts)` → `S`

在容器 `el`（class `stage`，position:relative）里建好渲染器、场景、相机、轨道控制、灯光、雾、网格地面、标签层、悬停提示、粒子池，并开始渲染循环。

opts：`fov`（40）、`floor`（地面 y，默认 −6）、`maxParticles`（1500）、`particleSize`（0.035）。

| 成员 | 说明 |
| --- | --- |
| `S.scene` `S.camera` `S.controls` `S.renderer` `S.grid` | three.js 对象 |
| `S.add(groupId, ...objects)` | 把物体加进场景并归到一个分组，分组决定显示 |
| `S.show(groupId, on=true, delay=0)` | 显示 / 隐藏分组。`delay` 秒后出现；`delay<0` 表示立即出现、不播放生长动画 |
| `S.visible(groupId)` | 分组此刻是否可见 |
| `S.box(id, {x,y,w,h})` | 注册一个部件的外框，用于镜头取景和星空范围（`NV.wall` 自动注册） |
| `S.fit(ids, dir=S.DIR, k=1.05)` | 计算把这些部件装进画面的镜头位置，返回 `{p, t}` |
| `S.fitAll()` | 总览取景（从稍高的方向看全部部件） |
| `S.fly(fit, dur=1.1)` | 镜头飞过去；用户一拖动就取消 |
| `S.refit` | 设为一个返回当前取景的函数，窗口尺寸变化时自动重新取景 |
| `S.label(html, [x,y,z], o)` | HTML 标签。o：`group`（跟随分组显示）、`cls`（`sm ac vi res ch op pred tag`）、`minPPU`（每世界单位至少多少像素才显示）、`title`（远景时隐藏 `<span>` 副标题）、`href`（变成链接，配 `cls:'tag'`）、`when()`（额外的显示条件）。返回 `{el}` |
| `S.spark(a, b, {delay, color, dur})` | 一个飞行粒子，从 `Vector3 a` 沿弧线飞到 `b` |
| `S.clearSparks()` | 清掉还在飞的粒子（切换步骤时调用） |
| `S.pick(event, meshes)` | 射线拾取，返回 three.js 的 intersection |
| `S.hover(fn)` | 悬停提示：`fn(event)` 返回 `{html}` 或 `null` |
| `S.onFrame(fn)` | 每帧回调 `fn(now, dt)` |

## 星空

| 函数 | 说明 |
| --- | --- |
| `NV.stars(S, opts)` | 配合 `NV.stage`：在所有部件注册外框之后调用，自动转动、自动跟随画布尺寸 |
| `NV.starsFor(scene, boxes, opts)` | 给自己写场景代码的页面用：`boxes` 是部件外框 `[{x,y,w,h}]`，返回 `THREE.Points`。每帧设 `points.rotation.y = 秒数 * 0.012`（减少动画时不转） |
| `NV.starsSize(points, h, pr)` | 画布高度 `h`（CSS 像素）或像素比 `pr` 变化时调用 |

1400 个冰蓝、暖橙小光点，按场景宽度等比放大，绕中心约 9 分钟转一圈。opts：`count`、`seed`、`opacity`（0.8）、`center:[x,y,z]` 和 `k`（放大倍数，直接指定时不按外框计算）。

## `NV.wall(S, opts)` → `W`

rows×cols 个方块排在 xy 平面上，朝 z 方向长出厚度。

opts：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `id` | 必填 | 分组 id，也是外框 id |
| `x` `y` | 必填 | 中心位置 |
| `rows` `cols` | 1 | 行列数 |
| `cell` | 0.3 | 格子间距（方块边长是它的 0.9） |
| `kind` | `'sign'` | `'sign'` 正负配色；`'mag'` 冰白按大小；`'ice'` 固定冰白 |
| `mat` | `'lit'` | `'lit'` 发光方块；`'vox'` 磨砂半透明 |
| `scale` | 1 | 多大的值算"最亮、最厚" |
| `depth` | `[.1,.95]` | 最薄和最厚 |
| `fixedDepth` | 0 | 大于 0 时厚度固定 |
| `label` `sub` | | 部件标题和副标题（远景只留标题） |
| `rowLabels` | false | 左侧行号 |
| `cascade` | 0.03 | 逐格出现的间隔秒数 |
| `values` | | 初始值 |

| 成员 | 说明 |
| --- | --- |
| `W.set(values)` | 一维或二维数组，重新着色、重算厚度 |
| `W.get(r, c)` | 读值 |
| `W.pos(r, c, z)` | 格子的世界坐标，连线和粒子用 |
| `W.focus(row or null)` | 聚焦一行，其余压暗 |
| `W.flash()` | 闪一下青绿（参数刚被更新） |
| `W.mesh` `W.title` | InstancedMesh；标题标签（可改 `W.title.el.innerHTML`） |

## `NV.links(S, opts)` → `L`

一组贝塞尔连线。opts：`from`、`to`（两个 wall）、`pairs`（`[[r,c,r2,c2], ...]`）、`mode`（`fwd` `grad` `upd`）、`group`（默认跟随 `to` 的分组；想让连线单独出场就给它自己的 id）、`seed`。

| 成员 | 说明 |
| --- | --- |
| `L.weights(ws, dim)` | 每条线的权重：颜色看正负，亮度看相对大小；`dim(i)` 为 true 的线压暗 |
| `L.spark(delay=0, per=2, only)` | 沿每条线放 `per` 个粒子；`only(i)` 过滤 |

## `NV.arc(S, opts)`

残差连接那样的弧线加箭头。opts：`group`、`from:[x,y]`、`to:[x,y]`、`peak`（弧顶 y）、`color`、`label`。

## `NV.steps(opts)` → `ctl`

opts：`steps`（每项至少有 `t`）、`dots`、`prev`、`next`、`play`（按钮元素）、`onGo(i, {anim, prev})`、`dwell`（4.8）、`hash`（true，支持 `#s3`）、`playText` `pauseText`。

`ctl.start()` 按网址里的 `#sN` 进入第一步；`ctl.go(i, anim)`；`ctl.setPlay(bool)`；`ctl.cur`。

## 面板

| 函数 | 说明 |
| --- | --- |
| `NV.tex(t)` | 一条 TeX → MathML 字符串 |
| `NV.formulas(el, list)` | 一组公式写进 `.fx` 容器，每条一行 |
| `NV.code(el, lines, hl, opts)` | 代码面板。`lines` 每项 `[代码, 注释?, 是否实时?]`，以 `#` 开头的整行显示成注释色；`hl` 是要高亮的行号。opts：`kw` 关键字正则（默认 `NV.KW`）、`alignTo`（`'all'` 或 `'commented'`，按哪些行对齐注释）、`maxCol` 注释最多从第几列开始、`minPad` 最少空格、`cmCls(i)` 给整行注释加 class |
| `NV.backHTML(items, head)` | 回扣列表 HTML。`items` 每项 `{href, title, why}` |

## 页面里一个步骤的写法

```js
{t:'反向梯度', show:['G'], fo:['X','E','G'], fl:['XG','EG'], code:[9,10],
 d:'讲解，2 到 4 句。',
 f:i=>['\\frac{\\partial L}{\\partial W} = \\frac{2}{24}X^\\top E', `\\frac{\\partial L}{\\partial w_{11}} = ${NV.live(D.G[0][0])}`],
 back:[{href:'第4层的网址#s8', title:'第4层 · 反向传播', why:'链式法则把误差一路传回每个旋钮'}],
 fw:'往后看：这个零件在后面哪里还会出现。'}
```

`go(i)` 的通常写法见 `assets/gallery.html`：此步之前出现的部件立即显示，此步新出现的部件延迟 0.9 秒（等粒子飞到），之后的部件隐藏；此步的 `fl` 放粒子；最后 `S.fly(取景)`。
