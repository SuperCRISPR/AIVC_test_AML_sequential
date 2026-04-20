# AIVC_DIPG

本仓库是一个基于 `scGPT` 的多阶段虚拟细胞工作流（proof-of-concept），用 AML 公共数据模拟 DIPG 目标场景：
- 用 `perturb-seq` 学习“基因扰动 -> 表达变化”的能力。
- 用多患者组织单细胞数据学习“真实患者异质性”。
- 在 Phase 5 系统比较 `Phase 3` 与 `Phase 4` 的泛化、稳定性与外部迁移。

## 1. 项目与模型结构

### 1.1 目录结构（根目录）
```text
AIVC_DIPG/
├── Phase_1/   # 预训练模型部署与运行时验证
├── Phase_2/   # 数据下载、预处理、划分
├── Phase_3/   # perturb-seq fine-tune 与评估
├── Phase_4/   # tissue 继续训练与评估（含保留能力）
├── Phase_5/   # 跨阶段比较、异质性、bootstrap、外部验证
├── doc/       # 总体蓝图与计划/报告
├── reference_articles/
├── README.md
└── final_report.md
```

### 1.2 模型演进结构
```text
Phase_1 (frozen pretrained scGPT)
    └── Phase_3: perturb fine-tuned model
            输入: GSE200201 (perturb-seq; condition + perturbation_gene)
            输出: perturb 预测能力
                    └── Phase_4: tissue-adapted model
                            输入: GSE116256 (patient tissue; patient/state labels)
                            策略: tissue 继续训练 + replay(Phase3细胞)
                            输出: tissue 表现提升 + perturb 保留能力变化

Phase_5:
    - cross-stage metrics (Phase1/3/4)
    - same_patient_diff_state vs diff_patient_same_state
    - bootstrap stability
    - external validation on GSE130756
```

## 2. 数据集与作用

| 数据集 | 规模（当前汇总） | 在项目中的角色 | 关键信息字段 |
|---|---:|---|---|
| `GSE200201` | 39,402 cells, 36,717 genes, 977 perturbations | Phase 3 扰动学习主数据 | `condition`, `perturbation_gene`, `split` |
| `GSE116256` | 41,090 cells, 43 samples, 24 patients | Phase 4 组织域训练与内部异质性评估 | `patient_id`, `cell_state`, `malignancy`, `split` |
| `GSE130756` | 450,000 cells, 45 samples, 43 patients | Phase 5 外部迁移验证 | `patient_id`, `sample_id`, `analysis_state` |

## 3. 关键输出文件对应关系

### 3.1 Phase 3
- `Phase_3/artifacts/eval/metrics.csv`: 冻结模型 vs Phase3 模型总体指标（MSE/MAE/Pearson）。
- `Phase_3/artifacts/eval/perturbation_metrics.csv`: 分扰动基因指标（含 `pearson_delta_vs_ctrl`, `topk_delta_overlap`）。
- `Phase_3/artifacts/figures/eval/*.png`: Phase 3 评估图。
- `Phase_3/artifacts/output/<run_id>/model/best_model.pt`: Phase 3 最优权重。

### 3.2 Phase 4
- `Phase_4/artifacts/eval/tissue_metrics.csv`: 三模型在 tissue 任务指标。
- `Phase_4/artifacts/eval/patient_metrics.csv`: 分患者 tissue 指标。
- `Phase_4/artifacts/eval/retention_summary.csv`: 三模型在 perturb 保留任务指标。
- `Phase_4/artifacts/eval/retention_phase3/` 与 `retention_phase4/`: 复用 Phase3 评估逻辑的保留能力明细。
- `Phase_4/artifacts/figures/*.png`: tissue + retention 评估图。

### 3.3 Phase 5 Core
- `Phase_5/artifacts/metrics/cross_stage_tissue_metrics.csv`: Phase1/3/4 tissue 指标对比（含 log10 指标）。
- `Phase_5/artifacts/metrics/cross_stage_retention_metrics.csv`: Phase1/3/4 perturb 保留对比。
- `Phase_5/artifacts/tables/pairwise_distance_category_summary.csv`: 三类距离汇总  
  `same_patient_diff_state`, `diff_patient_same_state`, `diff_patient_diff_state`。
- `Phase_5/artifacts/tables/patient_state_pairwise_distances.csv`: 成对距离明细。
- `Phase_5/artifacts/tables/top20_selected_perturbations.csv`: top20 扰动面板来源。
- `Phase_5/artifacts/tables/top20_retention_delta.csv`: Phase4 相对 Phase3 的 top20 保留退化/变化。
- `Phase_5/artifacts/reports/heterogeneity_summary.json`: 异质性分析汇总（组数、距离类别、top perturbations）。
- `Phase_5/artifacts/figures/*.png`: cross-stage、热图、PCA、箱线图。

### 3.4 Bootstrap Validation
目录：`Phase_5/artifacts/bootstrap_validation/`
- `generalization_ratio_summary.csv`: `R = D(same_patient_diff_state) / D(diff_patient_same_state)` 汇总。
- `bootstrap_group_stability.csv`: 各 group 的 bootstrap 方差与置信区间宽度。
- `bootstrap_model_summary.csv`: 模型级稳定性汇总（mean variance / mean CI width）。
- `bootstrap_ci_pairwise_distances.csv`: 成对距离的 bootstrap CI。
- `bootstrap_summary.json`: 本次运行参数和总览。
- `figures/*.png`: bootstrap 对比可视化。

### 3.5 External Validation
目录：`Phase_5/artifacts/external_validation/`
- `external_reconstruction_metrics.csv`: 三模型在外部队列重建指标。
- `external_pairwise_distances.csv`: 外部队列成对距离明细。
- `external_distance_category_summary.csv`: 外部距离类别均值。
- `external_generalization_ratio.csv`: 外部 `R`（若可计算）。
- `external_generalization_ratio_status.json`: 外部 `R` 可用性状态与缺失原因。
- `internal_vs_external_structure_correlation.csv`: 内外部结构相关性。
- `external_bootstrap_summary.csv`: 外部 bootstrap 稳定性。
- `external_validation_summary.json`: 外部验证总摘要。
- `figures/*.png`: 外部迁移可视化图。

### 3.6 Sampling Perturbation Check
目录：`Phase_5/artifacts/sampling_perturb_check/`
- `candidate_perturbation_scores.csv`: 候选扰动基因强度分数。
- `panel_top20.csv`: 采样流程得到的 top20 扰动面板。
- `response_genes_top100.csv`: 响应最强 100 基因。
- `strongest_perturbation_heatmap.png`: 采样扰动热图。
- `summary.json`: 采样运行配置和摘要。

## 4. 全流程运行命令（带注释）

建议在项目根目录执行，且全程使用 `AIVC_DIPG` 环境。

```bash
# ========== 0) 环境 ==========
conda activate AIVC_DIPG
cd /media/sshuser/ExtData1/data/AIVC_DIPG

# 可选：确认当前 Python
which python
python -V

# ========== 1) Phase 1 ==========
# 运行时检查（可设置 --require-gpu true/false）
python ./Phase_1/src/check_runtime.py --output-dir ./Phase_1/artifacts/runtime --require-gpu false
# 预训练模型 smoke test
python ./Phase_1/src/run_scgpt_smoke_test.py \
  --checkpoint-dir ./Phase_1/artifacts/checkpoints/blood \
  --output-dir ./Phase_1/artifacts/smoke_test

# ========== 2) Phase 2 ==========
# 下载 + 预处理 + 划分（统一入口）
python ./Phase_2/src/run_phase2.py

# ========== 3) Phase 3 ==========
# 准备 perturb 数据
python ./Phase_3/src/prepare_phase3_perturb_data.py
# 快速冒烟训练
python ./Phase_3/src/run_phase3_smoke.py
# 小规模 test 配置验证
python ./Phase_3/src/train_scgpt_perturb.py --test true
# 正式训练
python ./Phase_3/src/train_scgpt_perturb.py

# 找到最近一次 Phase3 训练目录（示例）
ls -dt ./Phase_3/artifacts/output/* | head -n 1
# 评估（将 <phase3_run> 换成实际时间戳目录）
python ./Phase_3/src/evaluate_scgpt_perturb.py \
  --finetuned-dir ./Phase_3/artifacts/output/<phase3_run>/model
# 绘图
python ./Phase_3/src/plot_phase3_results.py \
  --metrics-csv ./Phase_3/artifacts/eval/metrics.csv \
  --perturbation-metrics-csv ./Phase_3/artifacts/eval/perturbation_metrics.csv \
  --output-dir ./Phase_3/artifacts/figures/eval

# ========== 4) Phase 4 ==========
# 准备并注释 tissue 数据
python ./Phase_4/src/prepare_phase4_tissue_data.py --dataset GSE116256
python ./Phase_4/src/annotate_phase4_tissue.py \
  --input-h5ad ./Phase_4/artifacts/data/GSE116256_tissue.h5ad \
  --output-h5ad ./Phase_4/artifacts/data/GSE116256_tissue.annotated.h5ad

# 快速冒烟训练
python ./Phase_4/src/run_phase4_smoke.py
# 小规模 test 配置验证
python ./Phase_4/src/train_scgpt_tissue.py --test true
# 正式训练
python ./Phase_4/src/train_scgpt_tissue.py

# 找到最近一次 Phase4 训练目录（示例）
ls -dt ./Phase_4/artifacts/output/* | head -n 1
# 评估（将 <phase4_run> 换成实际时间戳目录）
python ./Phase_4/src/evaluate_scgpt_tissue.py \
  --finetuned-dir ./Phase_4/artifacts/output/<phase4_run>/model
# 绘图
python ./Phase_4/src/plot_phase4_results.py \
  --tissue-metrics-csv ./Phase_4/artifacts/eval/tissue_metrics.csv \
  --patient-metrics-csv ./Phase_4/artifacts/eval/patient_metrics.csv \
  --retention-summary-csv ./Phase_4/artifacts/eval/retention_summary.csv \
  --output-dir ./Phase_4/artifacts/figures

# ========== 5) Phase 5 Core ==========
python ./Phase_5/src/discover_phase5_inputs.py
python ./Phase_5/src/evaluate_cross_stage_models.py
python ./Phase_5/src/evaluate_perturbation_retention.py
python ./Phase_5/src/analyze_response_heterogeneity.py
python ./Phase_5/src/cluster_response_patterns.py
python ./Phase_5/src/plot_phase5_results.py

# 也可一键运行（等价串行）
python ./Phase_5/src/run_phase5.py

# ========== 6) Phase 5: Bootstrap ==========
# 正式运行
python ./Phase_5/src/bootstrap_validation.py --B 50 --batch-size 64
# 快速测试
python ./Phase_5/src/bootstrap_validation.py --test true --B 5 --batch-size 16
# 仅调试可用 CPU 回退（不建议用于正式结果）
python ./Phase_5/src/bootstrap_validation.py --B 5 --allow-cpu-fallback true

# ========== 7) Phase 5: External Validation (GSE130756) ==========
# 标准运行
python ./Phase_5/src/external_validation.py \
  --B 20 \
  --batch-size 64 \
  --max-cells-per-sample 2000 \
  --force-prepare true
# 仅调试可用 CPU 回退（不建议用于正式结果）
python ./Phase_5/src/external_validation.py --B 5 --allow-cpu-fallback true --test true

# ========== 8) Sampling-based Perturbation Check ==========
# 默认运行
python ./Phase_5/src/sampling_perturb_check.py
# 自定义参数示例
python ./Phase_5/src/sampling_perturb_check.py \
  --patients MUTZ3,AML997,AML328,AML707B,BM4,AML475 \
  --sample-size 5000 \
  --panel-size 20 \
  --response-genes 100 \
  --output-dir ./Phase_5/artifacts/sampling_perturb_check
```

## 5. 当前已验证关键 checkpoint
- Phase 1: `Phase_1/artifacts/checkpoints/blood`
- Phase 3: `Phase_3/artifacts/output/20260416_204941/model/best_model.pt`
- Phase 4: `Phase_4/artifacts/output/20260417_133037/model/best_model.pt`

