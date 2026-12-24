# CPU 可移植模型包

BTC Select 使用模型包格式 v2 和 `btc-select-xgboost-cpu` 推理格式，引擎版本为 `freqai-xgb-portable-v1`。离线训练默认导出推理 v1 的单模型（`btc-select-ctl model train ... --package <file.btcmodel.zip>`）。支持集成推理的版本也能导入推理 v2，原有 v2 单模型包保持兼容。旧版 Python 序列化模型需要重新训练。

## 文件结构

```text
package.json
model/
  manifest.json
  report.json
  strategy.py              # 自定义策略快照
  side_B/
    model.json             # XGBoost Booster 原生 JSON
    inference.json         # 特征处理、校准参数及预测验证样本
  side_S/                  # 仅已训练的方向存在
    model.json
    inference.json
```

模型包保留逐文件大小及 SHA-256 完整性校验。不包含 `joblib`、`pickle`、训练日志、Optuna 数据库、断点或行情历史。

集成推理在相应方向目录使用 `model_1.json` 至 `model_N.json`，`inference.json` 按顺序记录成员 SHA-256。每个方向最多 8 个成员，外层包声明的推理版本取各方向的最高版本。

## 推理与验证

- 训练继续使用现有 CPU FreqAI XGBoost、特征和单调 Platt 校准算法。
- 特征处理保存训练时的特征顺序、常量特征筛选索引及 MinMaxScaler 数值参数。推理按相同顺序执行筛选、缩放及校准，无需恢复 Python 类实例。
- 单模型在缩放前将缺失值和无穷值转为零。集成模型跳过含非有限特征的候选，用保存的训练最小值和最大值执行 `2 × (x − lo) / (hi − lo) − 1`。两种缩放均不裁剪。
- 集成模型按保存顺序计算各成员的二分类概率，再取算术均值，最后做一次单调 Platt 校准。所有成员都须匹配特征数、迭代范围及 `binary:logistic` 目标。
- 保存时与内存中的 FreqAI 推理比对。导入、启用和加载模型时检查固定样本的特征变换、原始概率和校准概率。概率绝对容差固定为 `1e-6`，包内无法提高容差。
- 无法识别的处理流水线直接拒绝保存。支持的处理包括常量筛选、MinMax 缩放和单调 Platt 校准。
- 各侧文件通过同卷临时目录准备、验证，再使用 `os.replace` 写入。模型包继续使用临时 ZIP 和原子替换，覆盖导入保留原目录回滚机制。

## 打包、校验与桌面导入

离线 CLI 提供完整的模型包流转命令（无需桌面运行或授权，详见 [Agent 使用说明](agent-training.md)）：

```sh
# 训练结束立即打包（Stage 2 冻结评估）
btc-select-ctl model train --symbol BTC --input /path/to/isolated_data \
  --output /tmp/btc-research/stage2 --config /path/to/config.json \
  --version frozen-v1 --frozen-from /tmp/btc-research/stage1/report.json \
  --package /tmp/btc-research/frozen-v1.btcmodel.zip --json

# 将现有模型目录（单模型 v1 或集成 v2）打包为 .btcmodel.zip
btc-select-ctl model export --model-dir /tmp/btc-research/stage2 \
  --out /tmp/btc-research/frozen-v1.btcmodel.zip --force --json

# 校验 ZIP 校验和、原生 CPU Booster、验证探针（atol=1e-6）与可选历史回放
btc-select-ctl model verify --package /tmp/btc-research/frozen-v1.btcmodel.zip \
  --input /path/to/isolated_data --replay-out /tmp/btc-research/replay.csv \
  --tier 55 --json
```

`model export` 会校验 `manifest.json` / `report.json` 身份与推理文件，自动带上自定义策略的 `strategy.py` 快照并返回包文件 SHA-256。`model verify` 的回放包含训练样本，仅用于推理一致性复核。

桌面端在「模型管理」页点击 **导入模型包** 选择 `.btcmodel.zip`，导入前执行相同校验；导入后不会自动启用，用户可查看参考指标与回放，再手动 **启用版本** 或 **停用盯盘**，也可 **导出模型** 或对空闲版本 **删除版本**。不要直接向用户真实数据目录写入模型文件。

## 冻结 B55 研究模型

`macd4h-deep-core12-72hfit-168hnotp-v1.btcmodel.zip` 保留原归档的五个 Booster、12 维特征和前向样本外校准。从「模型管理 → 导入模型包」选择 ZIP，随后在 BTC 版本列表打开「B55 离线复核」。带参考回放的包会显示最近的历史 B55 信号及校准概率。支持此集成格式的桌面与引擎版本须配套使用。

模型在 UTC 4h 收盘为多头候选评分，同一段连续资格内仅标记首个概率达到所选门槛（研究默认 55%）的候选。训练目标以次根 15m 开盘入场，72h 内按 2.5 ATR 止盈、2 ATR 止损及超时规则结算，完整开平扣 0.14%。回放只检查入场评分与去重。独立研究中的 168h 无固定止盈退出规则不会在桌面执行。模型无 S 侧，封存未验收；不会自动启用，但可在桌面确认后「手动启用」仅作实时提醒（界面持续标注 `手动启用` 与 `封存未验收`，不伪造验收通过状态）。

在仓库根目录运行[转换脚本](../scripts/package-frozen-long.py)可复建。将 `stage1/input` 替换为独立研究数据目录。脚本会核对归档与封存前输入的 SHA-256，输出路径须为新文件。

```sh
engine/.venv/bin/python scripts/package-frozen-long.py convert \
  artifacts/macd4h-deep-core12-72hfit-168hnotp-v1.research.zip \
  --input /path/to/stage1/input --output artifacts/frozen-long.btcmodel.zip

engine/.venv/bin/python scripts/package-frozen-long.py replay \
  artifacts/frozen-long.btcmodel.zip \
  --input /path/to/stage1/input --output artifacts/frozen-long-b55.csv
```

转换时省略 `--input` 仍会生成可导入模型，但报告不包含历史信号预览。回放仅接受与冻结记录一致的封存前副本，严格排除封存起点及之后的决策。历史回放包含训练样本，用于推理一致性复核。

## 跨系统边界

项目当前打包目标为 Windows x64 和 Linux x64。原生模型 JSON 避免 Python 对象序列化带来的路径、类定义和运行库状态依赖。目标系统仍需安装受支持的 CPU XGBoost 和特征计算依赖，必须同步对应合约的 15 分钟行情。

依赖及系统差异会显示警告。固定特征验证不覆盖行情到特征的全部计算，因此特征代码或语义发生变化时仍需更新引擎版本，并进行回放验证。不能保证任意依赖版本或所有 CPU 上逐位一致。

自定义策略快照仍是 Python 代码，须来自可信来源。导入及模型验证不会执行策略快照，后续回放和盯盘会执行策略。

`.github/workflows/model-portability.yml` 在 Windows 和 Linux 分别生成真实模型包，再在两个系统上交叉导入并验证。工作流需要在 GitHub Actions 中运行，本地单系统测试不能替代该验证。
