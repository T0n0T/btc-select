# 主图 JSON 指标文件

App 支持导入由外部 Agent 编写的 **主图指标 JSON 文件**。文件只描述公式和绘图输出；App 负责校验、本地计算、在 Lightweight Charts 主图绘制。公式运行时不需要 Agent 或大模型参与。

当前版本的范围内：

- 一个文件描述一个指标；
- 只接受主图叠加指标（`overlay=true`，JSON 中一般设置 `"pane": "price"`）；
- 接受 `plots`、`levels`、`fills`、`signals`、`background`、`barColors` 等绘图输出；
- 不接受 `strategy.*`、回测、下单、提醒，不支持直接导入 JavaScript 脚本；
- `pane: "separate"` 的独立副图指标暂不通过导入校验，保留给后续版本。

格式基于 `oakscriptjs` 的无代码 JSON 指标，由 `lightweight-charts-indicators` 的 `IndicatorRenderer` 绘制。安装版本锁定在 `oakscriptjs@0.29.0`、`lightweight-charts-indicators@0.30.0`。公式字段和函数说明以上游的 [无代码指标格式说明](https://github.com/deepentropy/oakscriptJS/blob/main/docs/no-code.md) 为准（上游文档可能继续更新）。

## 示例

可直接导入的示例：[examples/indicators/double-volume-color.json](../examples/indicators/double-volume-color.json)

加密适配示例（通达信阳包阴 / B2 / 卖出）：[examples/indicators/crypto-adapted-b2-signals.json](../examples/indicators/crypto-adapted-b2-signals.json)，适配口径见 [加密 B2 指标说明](crypto-b2-indicator.md)。

```json
{
  "title": "倍量K线变色",
  "shortTitle": "倍量变色",
  "pane": "price",
  "inputs": {
    "ratio": { "default": 2, "title": "倍量倍数", "min": 1.1, "step": 0.1 }
  },
  "values": {
    "isDoubleVolume": "volume >= previous(volume) * ratio"
  },
  "barColors": [
    { "title": "倍量", "when": "isDoubleVolume", "color": "orange", "opacity": 0.9 }
  ]
}
```

## 基本字段

| 字段 | 作用 |
|---|---|
| `title` | 必填。指标名称。同名指标再次导入会替换旧版本。 |
| `shortTitle` | 可选的短名称。 |
| `pane` | 当前必须为 `"price"`（或最终 `overlay` 为 true）。 |
| `inputs` | 参数及其默认值、范围、选项。第一版导入后使用默认值，尚未做参数面板。 |
| `values` | 命名公式，按顺序计算；后面的公式可以引用前面的值。 |
| `plots` | 主图折线、柱线等。 |
| `levels` | 固定水平线。 |
| `fills` | 两个绘图/水平线之间的填充。 |
| `signals` | 条件形状标记，例如买入箭头、卖出箭头。 |
| `background` | 条件背景色。 |
| `barColors` | 条件 K 线颜色，例如倍量变色。 |

公式按 K 线序列计算，可以引用 `open/high/low/close/volume` 等序列及前面的 `values`；常见函数包括 `sma`、`ema`、`rma`、`previous`、`highest`、`lowest`、`sum`、`atr`、`crossover`、`crossunder`。完整函数清单以安装包文档为准。

## 导入与保存

在图表上方工具栏打开 **主图公式**，点击 **导入 JSON**，选择 `.json` 文件。成功后会立即启用；失败时弹窗内显示具体错误。

- 同名（按 `title` 判定，大小写和首尾空格忽略）再次导入会替换原指标。
- 最多保存 16 个指标，单个文件上限 128 KB。
- 导入文件和当前启用的指标保存在应用本地存储中。
- 点击 **恢复默认** 停用公式，点击指标行切换。
- K 线样式由当前主图公式决定；原有均线仍独立显示。

## 让 Agent 自检

运行下面的命令，用同一份解析器和 320 根合成 K 线校验文件：

```sh
node --experimental-strip-types scripts/validate-indicator.mjs examples/indicators/double-volume-color.json
```

输出 `OK: 指标名` 表示结构、公式声明和试算均通过。合成数据校验不能代替真实图表核对，尤其是需要特别长历史或依赖某个合约数据的公式。

## 边界

- 只读的公式文件，不允许 JavaScript、`eval`、外部依赖或网络访问。
- 不支持通达信 / Pine 源码本身；需要外部 Agent 先翻译成 JSON。
- 独立副图指标、参数交互、提醒和跨周期/跨品种数据暂不在这版导入能力内。
- 公式只用于显示，不自动参与选币、训练或信号逻辑。

## 外部 Agent 直接导入

应用启动时会在数据目录的 `indicator-agent/grant.json` 生成独立的**指标导入授权**。它与研究授权分开存放，只能调用 `indicator.import`，研究授权也不能调用指标导入。桌面主窗口必须正在运行；CLI 会自动找到这份授权，不需要设置研究 grant。

```sh
btc-select-ctl indicator import --file examples/indicators/double-volume-color.json --json
```

- 默认导入后立即切换并显示；
- 加 `--no-activate` 只保存、不切换当前公式；
- 同名会替换旧指标；
- 成功结果包含 `id`、`title`、`replaced`、`activated`；
- 校验失败返回 `ok:false` 和具体 `error.message`，不会切换当前公式。

成功示例：

```json
{
  "ok": true,
  "protocol_version": 1,
  "request_id": "req-...",
  "result": {
    "id": "btc-imported-11mbsjd",
    "title": "加密适配 · 阳包阴 / B2 / 卖出",
    "replaced": false,
    "activated": true
  }
}
```

CLI 会等待主窗口用同一套 `oakscriptjs` 校验器完成校验后再返回；因此 Agent 拿到成功结果时，公式已经通过校验并激活。若使用自定义 `BTC_SELECT_DATA`，运行 CLI 时使用同一环境变量即可。也可以显式指定 `--grant <数据目录>/indicator-agent/grant.json`。
