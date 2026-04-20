# AIVC_DIPG Final Report

## 1. 项目解决的问题和实现方式
本项目要解决的问题是：能否在单细胞预训练模型基础上，通过融合 `perturb-seq` 与真实多患者组织数据，构建一个可用于“新患者扰动响应预测”的可运行流程。

实现方式采用分阶段策略：
- Phase 1：部署并验证 `scGPT` 预训练模型。
- Phase 2：构建 AML proof-of-concept 数据管线（下载、预处理、划分）。
- Phase 3：在 `GSE200201` 上进行 perturb fine-tune。
- Phase 4：在 `GSE116256` 上进行 tissue 继续训练（含 replay），再评估 perturb 保留。
- Phase 5：系统对比 `Phase1/Phase3/Phase4`，增加异质性、bootstrap 稳定性、外部队列迁移验证。

## 2. 各阶段主要完成内容与具体方法
### Phase 1
- 本地部署预训练 `scGPT`，完成 runtime 与 smoke test。
- 输出可复用 checkpoint：`Phase_1/artifacts/checkpoints/blood`。

### Phase 2
- 获取并整理三套数据：`GSE200201`（perturb）、`GSE116256`（internal tissue）、`GSE130756`（external tissue）。
- 完成 split 清单，避免训练/测试泄露。

### Phase 3
- 在 perturb-seq 数据上 fine-tune，输入除表达矩阵外还包含 `perturbation_gene` 标记（以 flag 进入模型）。
- 评估指标包含：
  - `MSE` / `MAE`
  - `pearson_mean_expression`
  - `pearson_delta_vs_ctrl`（对照差值相关）
  - `topk_delta_overlap`（top-k 扰动差异基因重叠）

### Phase 4
- 在多患者 tissue 数据继续训练，目标是增强真实患者域拟合能力。
- 使用 replay（回放部分 Phase3 细胞）减轻遗忘。
- 评估包括 tissue 表现、分患者表现、以及 perturb 保留能力。

### Phase 5
- 实现跨阶段统一评估框架。
- 增加以下关键验证：
  - `same_patient_diff_state / diff_patient_same_state` 比值（R）
  - bootstrap 稳定性
  - 外部队列迁移（GSE130756）

## 3. 数据集
| 数据集 | 规模（当前汇总） | 在项目中的作用 | 主要信息 |
|---|---:|---|---|
| GSE200201 | 39,402 cells；36,717 genes；977 perturbations | Phase3 训练扰动能力 | `condition`, `perturbation_gene`, `split` |
| GSE116256 | 41,090 cells；43 samples；24 patients | Phase4 训练 tissue 适配 + 内部异质性评估 | `patient_id`, `analysis_state`, `malignancy`, `split` |
| GSE130756 | 450,000 cells；45 samples；43 patients | Phase5 外部迁移验证 | `patient_id`, `analysis_state`（外部结构诊断显示每患者状态维度不足） |

## 4. 评估策略（如何得出结论）
### 4.1 三模型统一对比
在 Phase 5 对三种模型统一比较：
- `phase1_frozen`（预训练冻结）
- `phase3_perturb_finetuned`
- `phase4_tissue_adapted`

比较任务：
1. perturb 保留任务（来自 Phase3 评估逻辑）
2. tissue 重建任务（来自 Phase4 测试集）

### 4.2 异质性与泛化结构指标
对 `(patient, state, perturbation)` 聚合后的 response vector 进行成对距离计算，分三类：
- `same_patient_diff_state`
- `diff_patient_same_state`
- `diff_patient_diff_state`

并定义：
\[
R = \frac{D(\text{same\_patient\_diff\_state})}{D(\text{diff\_patient\_same\_state})}
\]
若 `R > 1`，表示“同患者跨状态差异”大于“同状态跨患者差异”。

### 4.3 bootstrap 稳定性
- 对同组细胞重复采样 `B=50`，比较 response vector 方差与置信区间宽度。
- 同时计算组间 pairwise distance 的 bootstrap CI。

### 4.4 外部迁移
- 在 GSE130756 上做三模型重建评估与结构迁移评估。
- 额外输出 “R 是否可计算” 的状态文件，避免误读。

## 5. 结论
### 5.1 模型对比
#### 5.1.1 perturb 数据集预测准确率
来源：`Phase_5/artifacts/metrics/cross_stage_retention_metrics.csv`

| 模型 | MSE | MAE | Pearson(mean expression) |
|---|---:|---:|---:|
| phase1_frozen | 9.2179e+02 | 9.3155 | -0.9914 |
| phase3_perturb_finetuned | 1.3089e-06 | 1.1406e-03 | 0.999999999976 |
| phase4_tissue_adapted | 2.5668e-05 | 1.4019e-03 | 0.999999999990 |

解读：
- Phase3 相比 Phase1，perturb 任务有数量级提升（MSE 约提升 `7.04e8` 倍）。
- Phase4 相比 Phase3 仍保留高精度，但出现遗忘；但相较于原始模型，精度仍然很高，因此总体准确度影响不大（MSE 约为 Phase3 的 `19.61x`，MAE 约 `1.23x`）。

图示：  
![Retention MSE](./Phase_5/artifacts/figures/cross_stage_retention_log10_mse.png)
![Top20 Delta](./Phase_5/artifacts/figures/top20_retention_delta_heatmap.png)

#### 5.1.2 tissue 数据集预测准确率
来源：`Phase_5/artifacts/metrics/cross_stage_tissue_metrics.csv`

| 模型 | MSE | MAE | Pearson(mean expression) |
|---|---:|---:|---:|
| phase1_frozen | 3.9098e+01 | 1.5792 | -0.9539 |
| phase3_perturb_finetuned | 1.3493e-06 | 1.1612e-03 | 0.999999999854 |
| phase4_tissue_adapted | 1.2961e-06 | 5.7423e-04 | 0.999999999985 |

解读：
- Phase4 在 tissue 任务最佳；与 Phase3 相比，MSE 小幅改善（约 `1.04x`），MAE 明显改善（约 `2.02x`）。
- 说明 Phase4 的主要增益确实在患者组织域。

图示：  
![Tissue MSE](./Phase_5/artifacts/figures/cross_stage_tissue_log10_mse.png)

#### 5.1.3 Phase4 是否更有“泛化潜力”
基于内部异质性结构（`pairwise_distance_category_summary.csv`）：
- Phase3: `R_euclidean = 1.026`
- Phase4: `R_euclidean = 1.513`

这说明在当前设置下，Phase4 更强调“状态分离/状态结构”，并增强了“同状态跨患者一致性”相对权重。  
但结合 perturb 保留退化可得：**Phase4 改善的是组织域泛化与稳定性，不是无条件提升 perturb 泛化。**

#### 5.1.4 bootstrap 与外部验证结果
1. bootstrap（`B=50`）：
- Phase3: mean variance `3.724e-13`，mean CI width `1.241e-05`
- Phase4: mean variance `7.267e-14`，mean CI width `8.588e-06`

结论：Phase4 预测稳定性高于 Phase3（方差更小、置信区间更窄）。

图示：  
![Bootstrap Variance](./Phase_5/artifacts/bootstrap_validation/figures/bootstrap_variance_comparison.png)

2. 外部队列（GSE130756）重建：
- Phase1: MSE `11.1848`，MAE `1.2165`
- Phase3: MSE `1.3522e-06`，MAE `1.1627e-03`
- Phase4: MSE `3.9535e-07`，MAE `4.7488e-04`（最佳）

3. 外部 R 指标可用性：
- `external_generalization_ratio_status.json` 显示 `available = false`  
  原因：外部队列缺少 `same_patient_diff_state` 配对（每位患者没有足够多状态）。

4. 内外部结构相关：
- 当前仅有 2 个类别时相关系数易退化为 `±1`，统计解释力有限。

图示：  
![External Correlation](./Phase_5/artifacts/external_validation/figures/internal_vs_external_correlation.png)

### 5.2 生物学结论
#### 5.2.1 患者间异质性 vs 细胞状态异质性
根据 `pairwise_distance_category_boxplot.png` 与距离汇总：
- 两个模型中都满足  
  `same_patient_diff_state > diff_patient_same_state`（欧氏距离）
- 说明在当前 perturb panel 下，细胞状态差异至少不弱于患者身份差异。
- 同时 `diff_patient_diff_state` 通常最大，符合“患者+状态共同变化时差异最大”。

图示：  
![Pairwise Boxplot](./Phase_5/artifacts/figures/pairwise_distance_category_boxplot.png)

#### 5.2.2 哪些基因扰动更容易引起强变化
1. 在 sampling 检查中（`candidate_perturbation_scores.csv`）：
- 最强候选为 `PBRM1`，后续包括 `ARID1B`, `SMARCC1`, `SMARCD3`, `SMARCE1`, `SMARCA2` 等。
- 这些基因多数属于 SWI/SNF（BAF/PBAF）染色质重塑复合体，和 AML 染色质调控背景一致。

2. 在 Phase3 vs Phase4 可直接比较的 top20 保留子集里：
- `BCL7C` 与 `SMARCA2` 的 Phase4 MSE 分别约为 Phase3 的 `17.59x` 与 `17.42x`，提示这些扰动方向在 tissue 继续训练后发生明显退化。

3. 响应基因侧（`response_genes_top100.csv`）：
- 高频出现在 `EEF1A1`, `MALAT1`, `TPT1`, `B2M`, `HMGB1` 等基因。
- 更像是全局应激/转录翻译相关响应，仍需结合差异表达与通路富集做机制确认。

## 6. 科学问题的解决程度
### 已解决
- 工程上完成了“预训练模型 + perturb + tissue”联合训练与评估闭环。
- 证实了关键 trade-off：  
  **Phase4 提升 tissue 表现与稳定性，但相对 Phase3 出现 perturb 保留下降。**
- 增加了泛化评估框架：结构比值、bootstrap、外部迁移。

### 尚未完全解决
- 尚未直接证明“对未见患者的真实 perturb 结局可高置信泛化”，因为缺少“未见患者 perturb-seq 真值”基准。
- 外部队列在状态维度不足，导致 R 指标不可计算，限制了迁移结论强度。

## 7. 模型不足与改进方向
### 7.1 序贯训练的结构性缺陷
当前是 `Phase3 -> Phase4` 的序贯继续训练，存在典型 support mismatch：
- perturb 域与患者组织域的生成机制不同；
- 简单序贯优化会让后阶段目标覆盖前阶段能力（遗忘）。

因此，若目标是“未见患者 perturb 可泛化”，仅序贯训练不够。

### 7.2 结合 reference_articles 的后续改进建议
1. 从“合并数据”升级为“分层融合”：
- 共享编码器 + 域适配器（CRISPRi / Patient / Drug）。

2. 引入 domain adaptation 与对比对齐：
- GRL 对抗域对齐，配合跨域对比学习，减少域偏移。

3. 使用显式干预算子：
- 在潜空间建模 `z' = z + Delta(z, c)`，将 CRISPRi 作为因果锚点。

4. 训练层面的不平衡控制：
- 域加权、患者加权、扰动条件加权，或元学习权重网络。

5. 增加真实 benchmark：
- 最重要的是补“未见患者 perturb-seq 真值测试集”，否则泛化结论无法最终闭环。

6. 扩展到药物域与不确定性：
- 将 drug domain 纳入同一干预框架，并输出不确定性估计以支持临床前筛选优先级。

## 8. 总结
本项目已经完成了一个可执行、可复现、可扩展的多域虚拟细胞原型。  
就当前证据而言，最稳健的结论是：
- **Phase3 是 perturb 能力峰值模型；**
- **Phase4 是 tissue 泛化与稳定性更优模型；**
- **“对未见患者的可靠 perturb 泛化”尚需更强外部真值基准来最终证明。**
