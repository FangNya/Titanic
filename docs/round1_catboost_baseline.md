# Titanic 第一轮 CatBoost GPU 基线复盘

## 1. 本轮结果

本轮建立了一个带人工特征工程的 CatBoost 多 GPU 集成基线，并生成了可提交到 Kaggle 的预测文件。

| 项目 | 结果 |
|---|---:|
| Kaggle 线上 Accuracy | **0.78947** |
| OOF Accuracy（阈值 0.5） | 0.84736 |
| OOF Accuracy（阈值 0.538） | 0.85185 |
| OOF ROC AUC | 0.87805 |
| OOF Logloss | 0.42959 |
| 训练模型数量 | 15 个交叉验证模型 + 1 个全量模型 |
| 测试集预测生还人数 | 136 / 418（32.54%） |

线上提交文件是项目根目录下的 `titanic_catboost_submission.csv`。

> 重要说明：Kaggle 的 `test.csv` 不包含 `Survived`，因此线上分数 `0.78947` 才是这一轮模型在隐藏测试标签上的真实结果。本地 OOF 指标用于开发和模型比较，不能视为 Kaggle 分数。

## 2. 本轮代码和产物

| 文件 | 作用 |
|---|---|
| `train_baseline.py` | 数据校验、特征工程、交叉验证训练、阈值选择和提交文件生成 |
| `evaluate_test.py` | 重新加载 15 个折模型，对 `test.csv` 推理并校验提交结果 |
| `environment.yml` | Conda 环境和依赖声明 |
| `artifacts/metrics.json` | 本轮交叉验证指标、每折结果和训练版本 |
| `artifacts/feature_importance.csv` | 全量 CatBoost 模型的特征重要性 |
| `artifacts/oof_predictions.csv` | 训练集 OOF 概率和预测，属于可再生成产物，未提交 Git |
| `artifacts/test_predictions.csv` | 测试集概率、类别和置信度，属于可再生成产物，未提交 Git |
| `artifacts/models/*.cbm` | 15 个折模型和 1 个全量模型，体积较大，未提交 Git |
| `titanic_catboost_submission.csv` | 已上传 Kaggle 的最终二分类提交文件 |

整体执行流程如下：

```text
train.csv + test.csv
        │
        ▼
原始数据校验
        │
        ▼
合并两份乘客清单，进行不使用标签的特征工程
        │
        ▼
3 个随机种子 × 5 折 StratifiedKFold
        │
        ├── 生成训练集 OOF 概率
        └── 生成 15 份测试集概率
        │
        ▼
平均测试集概率 + OOF 阈值选择
        │
        ▼
titanic_catboost_submission.csv
```

## 3. 环境

Conda 环境名为 `kaggle-titanic`，核心版本如下：

| 依赖 | 版本 |
|---|---:|
| Python | 3.11.15 |
| pandas | 3.0.3 |
| scikit-learn | 1.9.0 |
| CatBoost | 1.2.8 |

环境还包含 Matplotlib、Seaborn、JupyterLab、ipykernel 和 Optuna。

激活环境：

```bash
source /home/lxy/miniforge3/etc/profile.d/conda.sh
conda activate kaggle-titanic
```

从配置文件重新创建环境：

```bash
conda env create -f environment.yml
```

## 4. 原始数据校验

训练入口函数 `train()` 读取前两份数据，`evaluate_test.py` 另外读取官方示例用于格式和预测差异检查：

- `train.csv`：891 行，包含目标列 `Survived`；
- `test.csv`：418 行，不包含目标列；
- `gender_submission.csv`：Kaggle 提供的提交格式示例。

`validate_raw_data()` 做了以下检查：

1. 训练集和测试集是否包含预期字段；
2. `PassengerId` 是否重复；
3. 训练标签是否只包含 `0` 和 `1`。

这一步不会提高模型分数，但能避免字段缺失、顺序错误或数据版本错误导致后续训练结果失真。

## 5. 特征工程

特征工程集中在 `engineer_features()`。训练集去掉 `Survived` 后与测试集拼接，再统一计算特征。

这样做的主要目的，是让票号人数、家庭人数等“乘客清单统计特征”在训练集和测试集上使用一致的统计口径。整个过程没有直接读取测试标签，因此不存在直接标签泄漏；不过它属于使用测试集分布的 transductive 特征工程，评估时仍需谨慎解释。

### 5.1 姓名特征

- `Title`：从姓名中提取 `Mr`、`Mrs`、`Miss`、`Master` 等称谓；
- `Surname`：提取并标准化姓氏；
- `NameLength`：姓名字符串长度；
- `Mlle`、`Ms` 合并为 `Miss`，`Mme` 合并为 `Mrs`；
- 低频称谓合并为 `Rare`。

称谓能同时表达性别、年龄和社会身份信息，是 Titanic 数据上较有效的人工特征。

### 5.2 家庭特征

- `FamilySize = SibSp + Parch + 1`；
- `IsAlone`：是否独自出行；
- `FamilySizeBand`：家庭规模分为 Alone、Small、Medium、Large；
- `FamilyGroup`：姓氏与家庭规模拼接；
- `FamilyManifestSize`：同一家庭组在完整乘客清单中出现的次数。

`FamilyGroup` 是高信息量特征，也会给随机交叉验证带来风险：同一家族成员可能分别落入训练折和验证折，使本地 OOF 分数偏乐观。

### 5.3 船票特征

- `TicketClean`：大写并移除空格、点和斜杠后的完整票号；
- `TicketPrefix`：移除数字后的票号前缀；
- `TicketGroupSize`：相同票号在完整乘客清单中出现的次数；
- `FarePerPerson = Fare / TicketGroupSize`。

同票乘客经常属于同一家庭或同行团体，因此票号组能补充家庭关系信息。

### 5.4 船舱特征

- `CabinDeck`：船舱号首字母，缺失时记为 `U`；
- `CabinCount`：一名乘客关联的船舱数量；
- `HasCabin`：是否记录了船舱号。

### 5.5 年龄、票价和人口统计特征

- `AgeMissing`、`FareMissing`：显式缺失标记；
- `AgeBand`：年龄分段；
- `FareBand`：票价分段；
- `Child`：年龄小于 16 岁；
- `Mother`：根据性别、年龄、子女数量和称谓推断；
- `WomanOrBoy`：女性或年龄小于 16 岁；
- `PclassCat`：将舱位等级同时作为类别变量使用。

### 5.6 最终输入特征

模型一共使用 30 个特征：

```text
Pclass, Sex, Age, SibSp, Parch, Fare, Embarked,
Title, Surname, NameLength,
FamilySize, IsAlone, FamilySizeBand, FamilyGroup, FamilyManifestSize,
TicketClean, TicketPrefix, TicketGroupSize,
CabinDeck, CabinCount, HasCabin,
AgeMissing, FareMissing, AgeBand, FareBand, FarePerPerson,
Child, Mother, WomanOrBoy, PclassCat
```

其中 12 个特征交给 CatBoost 按类别特征处理：

```text
PclassCat, Sex, Embarked, Title, Surname, FamilySizeBand,
FamilyGroup, TicketClean, TicketPrefix, CabinDeck, AgeBand, FareBand
```

类别特征中的缺失值统一转换为字符串 `Unknown`。数值型 `Age` 和 `Fare` 的缺失值保留给 CatBoost 处理，同时增加对应的缺失标记特征。

## 6. 为什么选择 CatBoost

CatBoost 适合这一轮基线的主要原因是：

1. 能原生处理字符串类别特征，不需要先做大量 one-hot 编码；
2. 对高基数的 `Surname`、`FamilyGroup` 和 `TicketClean` 更方便；
3. 树模型适合 Titanic 这种小型表格数据；
4. 支持 GPU 训练和多 GPU 设备配置；
5. 能直接输出概率，用于折模型集成和阈值选择。

需要注意：Titanic 只有 891 条训练数据，GPU 不会天然提高预测准确率。四张 A100 主要执行 CatBoost 的 GPU 计算；对于这么小的数据，多 GPU 通信开销可能大于计算收益。

## 7. 模型参数

`model_params()` 定义的核心参数如下：

| 参数 | 值 | 含义 |
|---|---:|---|
| `loss_function` | `Logloss` | 二分类训练损失 |
| `eval_metric` | 当前为 `Logloss` | 验证、选取最佳迭代和早停的指标；线上提交对应的旧训练实际为 `Accuracy` |
| `iterations` | 3000 | 最大树数量 |
| `learning_rate` | 0.025 | 较小学习率，配合较多迭代 |
| `depth` | 6 | 每棵树的深度 |
| `l2_leaf_reg` | 8.0 | 叶节点 L2 正则化 |
| `random_strength` | 0.5 | 分裂选择随机扰动强度 |
| `bootstrap_type` | `Bayesian` | 贝叶斯自助采样 |
| `bagging_temperature` | 0.5 | 贝叶斯采样随机程度 |
| `border_count` | 128 | 数值特征离散化边界数 |
| `one_hot_max_size` | 10 | 小规模类别特征 one-hot 阈值 |
| `task_type` | `GPU` | 使用 GPU 训练 |
| `devices` | `0:1:2:3` | 使用 4 张 GPU |
| `early_stopping_rounds` | 300 | 连续 300 轮无改善则停止 |

## 8. 实际提交模型与当前代码的配置差异

这一点必须单独记录。

本轮 Kaggle 得分 `0.78947`、`artifacts/metrics.json`、现有 `.cbm` 模型和提交文件来自第一次完整训练。那次训练实际以离散的 `Accuracy` 作为验证和早停指标。

第一次训练完成后发现，部分折的最佳迭代数只有 1 或 4。原因是 Accuracy 只在预测类别发生变化时才改变，不适合稳定地判断概率模型是否继续改善。因此源码中的 `eval_metric` 后来改成了连续的 `Logloss`。

Logloss 重训被中断，没有替换本轮模型和提交文件。因此：

- 学习现有提交结果时，应将它理解为“Accuracy 早停版本”；
- 阅读当前 `train_baseline.py` 时，会看到已经修正为 `Logloss`；
- 现在重新执行训练脚本会产生一个新模型，不会精确复现 `0.78947` 对应的旧模型；
- 这项修改应视为下一轮优化的起点，而不是本轮线上结果的一部分。

从旧训练的每折指标可以直接看到早停不稳定：

- `seed=2026, fold=3`：最佳迭代数为 1；
- `seed=3407, fold=3`：最佳迭代数为 1；
- `seed=3407, fold=4`：最佳迭代数为 4；
- 其他折的最佳迭代数最高达到 614。

如此大的差异说明早停结果对验证折的离散 Accuracy 波动非常敏感。

## 9. 交叉验证和集成

本轮使用 `StratifiedKFold`，保证每一折中生还与未生还乘客的比例大致一致。

训练配置为：

- 5 折交叉验证；
- 3 个随机种子：42、2026、3407；
- 总计训练 `3 × 5 = 15` 个折模型；
- 每个训练样本获得 3 个 OOF 概率，最后取平均；
- 每个测试样本获得 15 个预测概率，最后取平均。

核心逻辑可以概括为：

```python
for seed in seeds:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for train_idx, valid_idx in splitter.split(X, y):
        model.fit(X.iloc[train_idx], y.iloc[train_idx], eval_set=validation)
        oof[valid_idx] += model.predict_proba(validation)[:, 1]
        test_probability += model.predict_proba(X_test)[:, 1]
```

多随机种子集成能降低单次随机划分和 GPU 训练随机性的影响，但不能修复验证方案本身可能存在的家庭组泄漏。

## 10. 阈值选择

CatBoost 输出的是生还概率，最终提交需要 `0` 或 `1`。

`choose_threshold()` 在 `[0.30, 0.70]` 上搜索 401 个候选阈值，选择 OOF Accuracy 最高的阈值；若多个阈值并列，则选择最接近 0.5 的一个。

本轮选择结果是：

```text
decision_threshold = 0.538
```

阈值 0.5 时 OOF Accuracy 为 0.84736，调节到 0.538 后为 0.85185。

这个提升存在乐观偏差，因为阈值是在同一份 OOF 预测上选择并报告的。更严格的做法是使用嵌套交叉验证、单独验证集，或者固定 0.5 后只用 OOF 做模型选择。

## 11. 全量模型与提交模型的区别

训练结束后，代码会统计 15 个折模型的最佳迭代数，并取中位数作为全量模型的迭代数。本轮中位数为 194，因此额外训练并保存了：

```text
artifacts/models/catboost_full.cbm
```

这个全量模型主要用于保存一个完整训练集版本和计算特征重要性。

最终 `submission.csv` 使用的是 15 个交叉验证模型的平均概率，而不是 `catboost_full.cbm` 的单模型概率。折模型集成通常比单个全量模型更稳定。

## 12. 特征重要性

本轮全量模型排名靠前的特征为：

| 排名 | 特征 | 重要性 |
|---:|---|---:|
| 1 | `WomanOrBoy` | 23.50 |
| 2 | `Title` | 10.65 |
| 3 | `FarePerPerson` | 6.41 |
| 4 | `Fare` | 5.76 |
| 5 | `TicketGroupSize` | 5.33 |
| 6 | `Age` | 5.27 |
| 7 | `NameLength` | 5.17 |
| 8 | `FamilyGroup` | 4.69 |
| 9 | `Pclass` | 4.32 |
| 10 | `PclassCat` | 4.04 |

`WomanOrBoy` 重要性远高于其他特征，符合 Titanic 中“女性和儿童优先”的背景。但特征重要性只能表示模型使用该特征的程度，不能证明因果关系，也不能直接说明移除其他特征后分数一定下降。后续应通过消融实验验证特征的真实增益。

## 13. 本地 OOF 与 Kaggle 分数差距

调节阈值后的 OOF Accuracy 为 0.85185，Kaggle 为 0.78947，两者相差约 0.06238。

可能原因包括：

1. **家庭和票号组在随机折之间交叉。** 同一家庭或同一票号的乘客可能分别出现在训练折与验证折，本地验证能利用组内关联，导致 OOF 偏高；
2. **阈值在同一份 OOF 上优化。** 0.85185 同时包含模型拟合和阈值拟合带来的乐观偏差；
3. **早停指标不稳定。** 本轮实际使用 Accuracy 早停，部分模型只训练了 1 或 4 轮；
4. **样本量很小。** 891 条训练数据使不同分折、随机种子和测试集组成带来的方差都很明显；
5. **多随机种子只能缓解随机性。** 它不能消除验证泄漏或训练集与测试集之间的分布差异。

因此，下一轮不应只追求更高的随机 OOF Accuracy。首先需要建立更可信的验证方案，使本地提升更可能转化为 Kaggle 提升。

## 14. 如何运行

执行完整训练：

```bash
python train_baseline.py
```

指定 GPU、折数、种子或最大迭代数：

```bash
python train_baseline.py \
  --devices 0:1:2:3 \
  --folds 5 \
  --seeds 42 2026 3407 \
  --iterations 3000
```

重新加载 15 个折模型并验证测试集推理：

```bash
python evaluate_test.py
```

`evaluate_test.py` 会检查：

1. 是否恰好找到 15 个折模型；
2. 是否能对全部 418 条测试数据生成概率；
3. 新推理结果是否与 `submission.csv` 完全一致；
4. PassengerId 顺序和输出类别是否合法；
5. 测试集预测分布、置信度及与官方性别规则示例的差异。

## 15. 建议的代码学习顺序

建议按照以下顺序阅读代码：

1. `parse_args()`：理解训练脚本有哪些可配置参数；
2. `validate_raw_data()`：理解输入数据契约；
3. `engineer_features()`：逐组学习 pandas 字符串、分箱、分组计数和缺失值处理；
4. `model_params()`：理解 CatBoost 的容量、正则化和 GPU 参数；
5. `train()` 中的交叉验证循环：理解 fit/validation/OOF/test prediction 的数据边界；
6. `choose_threshold()`：理解概率如何转换为 Kaggle 所需的类别；
7. 最终模型、特征重要性和 CSV 输出；
8. `evaluate_test.py`：理解如何从磁盘加载模型并验证推理结果。

学习过程中建议重点回答这些问题：

- 为什么测试集没有标签时仍然可以参与无标签统计特征的计算？
- OOF 预测与直接在训练集上预测有什么区别？
- 为什么同一家族跨折会让验证分数偏高？
- 为什么 Accuracy 不适合作为概率模型的早停指标？
- 为什么 15 个折模型的平均概率通常比单模型更稳定？
- 为什么阈值调优也可能过拟合？

## 16. 下一轮优化方向

学习完本轮代码后，建议按以下优先级优化：

1. 使用当前已修改的 Logloss 早停完成一个稳定的新基线；
2. 增加按 `FamilyGroup` 或 `TicketClean` 分组的验证实验，与随机分层验证并行比较；
3. 对 30 个特征做消融实验，确认 `WomanOrBoy`、家庭组和票号组各自的真实贡献；
4. 避免在同一 OOF 上同时选择阈值和报告最终分数；
5. 在固定、可信的验证方案上使用 Optuna 调节 CatBoost 参数；
6. 尝试 CatBoost、LightGBM/XGBoost 和线性模型的概率融合；
7. 每次只改变一类因素，并保存配置、OOF 指标、预测文件和 Kaggle 分数。

本轮 `0.78947` 应保留为后续实验的线上基准。只有在验证方案相同、提交文件对应关系明确的前提下，新一轮结果才具有可比较性。
