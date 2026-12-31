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

### 语义色令牌（扩展）

在 `inputs`（`type: "color"` 的 `default`）、`plots`（含 `colorWhen`）、`levels`、`fills`、`signals`、`background`、`barColors` 的 `color` 字段中，可使用 `"up"` / `"down"` 令牌替代写死的红/绿。App 会按当前涨跌配色（绿涨红跌 / 红涨绿跌）与深浅主题动态解析并即时重绘，同时在本地存储和导出中保留原始 `"up"` / `"down"` 令牌（如 [crypto-adapted-b2-signals.json](../examples/indicators/crypto-adapted-b2-signals.json) 已将 `B2` 关键 K / 箭头设为 `"up"`、`卖出` 设为 `"down"`）。使用该令牌的 JSON 在交给原生 `oakscriptjs` 校验器前需先经过宿主预处理。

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

## 外部 Agent 导入与管理

应用启动时会在数据目录的 `indicator-agent/grant.json` 生成独立的**指标导入与管理授权**。它与研究授权分开存放，只能调用指标相关方法，研究授权也不能调用这些方法。桌面主窗口必须正在运行；CLI 会自动找到这份授权，不需要设置研究 grant。

### 导入

```sh
btc-select-ctl indicator import --file examples/indicators/double-volume-color.json --json
```

- 默认导入后立即切换并显示；
- 加 `--no-activate` 只保存、不切换当前公式；
- 同名会替换旧指标；
- 成功结果包含 `id`、`title`、`replaced`、`activated`；
- `activated` 表示操作完成后的状态；如果 `--no-activate` 的指标本来就已经激活，结果仍为 `true`；
- 校验失败返回 `ok:false` 和具体 `error.message`，不会切换当前公式。

导入成功示例：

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

### 查询

```sh
btc-select-ctl indicator list --json
```

返回当前指标和激活项，结果中的数组顺序与指标库一致：

```json
{
  "ok": true,
  "result": {
    "active_id": "btc-imported-11mbsjd",
    "indicators": [
      {
        "id": "btc-imported-11mbsjd",
        "title": "加密适配 · 阳包阴 / B2 / 卖出",
        "file_name": "crypto-adapted-b2-signals.json",
        "imported_at": 1797960000000,
        "active": true
      }
    ]
  }
}
```

### 切换、停止与删除

```sh
btc-select-ctl indicator activate btc-imported-11mbsjd --json
btc-select-ctl indicator activate "加密适配 · 阳包阴 / B2 / 卖出" --json
btc-select-ctl indicator deactivate --json
btc-select-ctl indicator remove btc-imported-11mbsjd --json
```

- `activate` 接受指标 `id` 或完整标题，匹配时忽略大小写；找不到返回 `not_found`（退出码 7）；
- `deactivate` 只停用当前主图公式，不删除指标；
- `remove` 删除指标；如果删除的是当前激活项，`active_id` 会变为 `null`，不会自动切到其他指标；
- 每次切换或删除都会立即更新本地指标库和当前主图。

### 导出

```sh
btc-select-ctl indicator export btc-imported-11mbsjd --out .\crypto-b2.json
btc-select-ctl indicator export btc-imported-11mbsjd --out .\crypto-b2.json --force
```

导出内容由当前保存的指标 spec 重新序列化，可直接作为 `indicator import --file` 的输入。已存在的目标文件默认不覆盖，需要显式加 `--force`。成功结果包含 `id`、`title`、`path` 和写入的 `bytes`。

CLI 会等待主窗口用同一套 store 和 `oakscriptjs` 校验器完成操作后再返回；因此 Agent 拿到成功结果时，本地指标库与主图状态已经更新。若使用自定义 `BTC_SELECT_DATA`，运行 CLI 时使用同一环境变量即可。也可以显式指定 `--grant <数据目录>/indicator-agent/grant.json`。
