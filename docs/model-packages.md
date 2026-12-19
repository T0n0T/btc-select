# CPU 可移植模型包

本 Demo 使用模型包格式 v2，推理格式为 `btc-select-xgboost-cpu` v1，引擎版本为 `freqai-xgb-portable-v1`。旧版 Python 序列化模型不再支持，需要重新训练。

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

## 推理与验证

- 训练继续使用现有 CPU FreqAI XGBoost、特征和单调 Platt 校准算法。
- 特征处理保存训练时的特征顺序、常量特征筛选索引及 MinMaxScaler 数值参数。推理按相同顺序执行筛选、缩放及校准，无需恢复 Python 类实例。
- 缺失值和无穷值在缩放前转为零，缩放后的值保持原有不裁剪行为。类别映射和实际预测迭代范围一并保存。
- 保存时与内存中的 FreqAI 推理比对。导入、启用和加载模型时检查固定样本的特征变换、原始概率和校准概率。概率绝对容差固定为 `1e-6`，包内无法提高容差。
- 无法识别的处理流水线直接拒绝保存，不会静默遗漏变换。只有当前使用的常量筛选、MinMax 缩放和单调 Platt 校准受支持。
- 各侧文件通过同卷临时目录准备、验证，再使用 `os.replace` 写入。模型包继续使用临时 ZIP 和原子替换，覆盖导入保留原目录回滚机制。

## 跨系统边界

项目当前打包目标为 Windows x64 和 Linux x64。原生模型 JSON 避免 Python 对象序列化带来的路径、类定义和运行库状态依赖。目标系统仍需安装受支持的 CPU XGBoost 和特征计算依赖，必须同步对应合约的 15 分钟行情。

依赖及系统差异会显示警告。固定特征验证不覆盖行情到特征的全部计算，因此特征代码或语义发生变化时仍需更新引擎版本，并进行回放验证。不能保证任意依赖版本或所有 CPU 上逐位一致。

自定义策略快照仍是 Python 代码，须来自可信来源。导入及模型验证不会执行策略快照，后续回放和盯盘会执行策略。

`.github/workflows/model-portability.yml` 在 Windows 和 Linux 分别生成真实模型包，再在两个系统上交叉导入并验证。工作流需要在 GitHub Actions 中运行，本地单系统测试不能替代该验证。
