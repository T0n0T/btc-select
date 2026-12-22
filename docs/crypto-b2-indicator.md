# 通达信主图摘取：阳包阴 / B2 / 卖出（加密适配）

示例文件：[examples/indicators/crypto-adapted-b2-signals.json](../examples/indicators/crypto-adapted-b2-signals.json)

只提取原通达信主图中的三个判断，不包含行业/概念/市值、财务数据、B1/B3/B4/B5、画线基准和长均线绘制：

- `XYBY`：阳包阴；
- `CUR_B2`：B2；
- `卖出条件`：KDJ 死叉 + 高位 + 趋势动量走弱。

## 原逻辑与适配

### 1. 阳包阴

原公式：

```text
MV5:=MA(V,5);
XYBY:=C>REF(O,1) AND REF(C,1)<REF(O,1) AND V>MV5*0.9 AND V>REF(V,1);
```

保持不变的核心：前一根为阴线、当前收盘高于前一根开盘、放量且量大于前一根。

加密适配：成交量均线由固定 5 根改为默认 **20 根 SMA**（`volumeAvgLength`），系数保留为输入项 `volumeBaselineRatio`。原因是加密市场 24/7 交易，5 根量均线短期噪声较大；如需更敏感可把周期改回 5。

### 2. B2

保留了 B2 的核心结构：

- 当日涨幅达到阈值、前一日涨幅低于阈值；
- 放量；
- 上影线不超过实体，收盘高于前收；
- 前一日 KDJ 的 J 值偏低且当日 J 值向上；
- 长期趋势过滤和价格位于趋势线之上。

加密适配：

| 原型 | 本文件 |
|---|---|
| 涨幅 `PCT>=3.7%`、前一日 `<3.7%` | `pct >= atrPct * 0.6`；前一日通过 `previous(...)` 比较，默认 `moveAtrMult=0.6` |
| 长趋势 `MA(C,14/28/57/114)` 均值 | 双 EMA 快线（默认 8）对比 EMA 慢线（默认 34） |
| `ST_L > LT_R*1.03` | `trendFast - trendSlow > ATR * 1.0`（`trendBreakawayAtrMult`） |
| 30 根内交叉/翻转统计 | 默认 20 根窗口；翻转不超过 2 次，可调 |
| 上市不足 114 根跳过过滤 | **移除**。加密永续没有 A 股式上市天数口径，统一要求历史足够并走趋势过滤 |
| `COUNT(RAW_B2, UP_DAYS+1)==1` | 当前 JSON 公式无法做动态 BARSLAST 窗口，改为固定 10 根窗口内只出现一次（`b2DedupeWindow`） |

因此 B2 不是逐字符照搬，而是沿用“低位 KDJ 转强 + 放量长阳 + 趋势确认”的结构，阈值按 ATR 和加密常用 EMA 重新表达。

### 3. 卖出

原公式：

```text
J1:=(MA(C,20)-REF(MA(C,20),1))/REF(MA(C,20),1)*100;
MJ1:=MA(J1,3);
卖出条件:=CROSS("KDJ.D"(5,2,3),"KDJ.K"(5,2,3))
          AND "KDJ.D"(5,2,3)>65
          AND J1<MJ1
          AND COUNT(J1>1,3)>=1;
```

保留的核心：KDJ 死叉、D 处于高位、趋势动量低于其短期均值、最近 3 根内出现过正动量。

加密适配：

- MA20 改为 EMA21，`J1` 改为 EMA21 的百分比变化（`sellTrendLength=21`）；
- 绝对 `J1 > 1%` 改为 `J1 > ATR% * 0.1`（`sellMomentumAtrMult`），随时间周期和波动自动缩放；
- `MJ1` 仍为动量 3 根简单均值；
- KDJ 仍用原 `(5,2,3)` 周期，但用等价衰减长度的 EMA 近似通达信 `SMA(X,N,M)`：K 平滑 EMA3，D 平滑 EMA5。

### KDJ 的近似说明

通达信 `SMA(X,N,M)` 是递归平滑（等价 EMA 的 alpha = M/N）。本文件用 EMA 的等价长度 `2N/M - 1` 近似：

- B2 的 KDJ(9,3,3)：K/D 都用 EMA5；
- 卖出的 KDJ(5,2,3)：K 用 EMA3，D 用 EMA5。

这不是逐点等价：由于 EMA 的初始化方式，前若干根可能与通达信不同，稳定后非常接近。JSON 无代码公式目前没有直接的 `SMA(X,N,M)` 或 `BARSLAST` 状态函数，这是第一版的已知边界。

## 参数

所有 `inputs` 都是输入项，例如 `moveAtrMult`、`trendSlowLength`、`sellDMin`。当前 App 还没有指标参数编辑面板，若想改默认值，请复制 JSON 修改对应 `default` 后重新导入（同名会替换旧指标）。

这些只是**图表信号**，没有做收益回测，也不自动接入训练或选币逻辑。
