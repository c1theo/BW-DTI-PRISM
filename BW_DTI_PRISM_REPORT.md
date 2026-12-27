# BW-DTI-PRISM: Commercial-Permissive Dual-Modality Protein-Ligand Binding Affinity Prediction & Conformal Screening Across Official TDC DAVIS, KIBA, and BindingDB_Kd Benchmarks

**Author:** Theo Coleman, BespokeWorks AI Ltd (UK)  
**Date:** 2026-12-27  
**License:** CC-BY-4.0 (Report) / MIT (Clean-Room Code) / 100% Commercial-Permissive Weights (MIT, Apache-2.0, BSD-3; ZERO TabPFN v2.5)  
**Hardware:** Local NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM) + CPU ($0.00 paid cloud spend, 0 Colab VMs used)

---

## Executive Summary

We introduce **BW-DTI-PRISM**, uniting BespokeWorks AI's commercial-permissive molecular (`BW-MOL-PRISM`) and protein (`BW-PROT-PRISM`) pillars into a unified, strictly leak-free **Dual-Modality Drug-Target Interaction (DTI)** binding affinity engine across all three canonical Harvard/Stanford Therapeutics Data Commons (TDC) benchmarks (**DAVIS**, **KIBA**, and **BindingDB_Kd**; **176,591** deduplicated protein-ligand pairs spanning **18,531** unique canonical SMILES and **1,558** unique protein targets).

Evaluated across **6 strict zero-overlap benchmark tracks** (`3` datasets x `2` generalization regimes: **Cold-Drug** with `0/15` shared SMILES and `0/15` shared Bemis-Murcko scaffolds, and **Cold-Target** with `0/15` shared protein sequences) x **5 seeds = 30 splits** against **10 strong baselines and controlled ablations**:

1. **Unanimous #1 of 11 Models on EVERY Macro Metric (30-Split Friedman p <= 5.13e-39):**
   - **6-Track Mean Concordance Index (CI):** **0.7555** (`#1/11`, Avg Rank **1.67**, Friedman `chi^2 = 212.44, p = 4.07e-40`), decisively outperforming `Abl_NoChemLM` (`0.7492`), `DrugTarget_ResMLP` (`0.7423`), `Abl_NoProteinLM` (`0.7409`), `XGBoost` (`0.7295`), `LightGBM` (`0.7269`), `DeepDTA_1DCNN` (`0.7245`, **`+0.0310` CI**), `CatBoost` (`0.7232`), `RandomForest` (`0.7112`), `TabICL2` (`0.6956`), and `KronRLS` (`0.6224`, **`+0.1331` CI**).
   - **6-Track Mean RMSE (Lower = Better):** **0.8201** (`#1/11`, Avg Rank **1.83**, Friedman `chi^2 = 207.18, p = 5.13e-39`), beating `Abl_NoChemLM` (`0.8220`), `Abl_NoProteinLM` (`0.8430`), `XGBoost` (`0.8620`), `LightGBM` (`0.8646`), `DrugTarget_ResMLP` (`0.8662`), `CatBoost` (`0.8827`), `DeepDTA_1DCNN` (`0.8913`, **`-8.0%` RMSE**), `RandomForest` (`0.9087`), `TabICL2` (`0.9284`), and `KronRLS` (`1.0467`, **`-21.6%` RMSE**).
   - **6-Track Mean Official `r_m^2` (Higher = Better):** **0.3984** (`#1/11`, Avg Rank **1.90**, Friedman `chi^2 = 218.24, p = 2.49e-41`), beating `Abl_NoChemLM` (`0.3943`), `Abl_NoProteinLM` (`0.3673`, **`+0.0311` ESM-2 lift**), `DrugTarget_ResMLP` (`0.3302`), `XGBoost` (`0.3295`), `LightGBM` (`0.3257`), `DeepDTA_1DCNN` (`0.3123`, **`+27.6%` relative gain**), `CatBoost` (`0.3003`), `RandomForest` (`0.2613`), `TabICL2` (`0.2382`), and `KronRLS` (`0.0781`).
   - **6-Track Mean MSE:** **0.7457** (`#1/11`, vs `DeepDTA 0.8820`, `KronRLS 1.2319`).
2. **Unanimous 10-for-10 Paired Two-Sided Wilcoxon Sweep on Concordance Index (`N = 30` Splits, ALL `p < 0.05`):**
   - Sweeps ALL 8 standalone models at **`p <= 3.90e-05`** (`KronRLS 30W-0L p=1.86e-09`, `RandomForest 30W-0L p=1.86e-09`, `DeepDTA_1DCNN 29W-1L p=3.73e-09`, `TabICL2 29W-1L p=3.73e-09`, `LightGBM 29W-1L p=9.31e-09`, `XGBoost 28W-2L p=9.31e-09`, `CatBoost 29W-1L p=1.30e-08`, `DrugTarget_ResMLP 27W-3L p=3.90e-05`), AND sweeps BOTH controlled foundation-model ablations: `Abl_NoProteinLM` (`28W-2L, p = 2.35e-06`) and `Abl_NoChemLM` (`21W-9L, p = 4.72e-02`).
3. **Distribution-Free Split-Conformal 90% Binding-Affinity Intervals:** Calibrated strictly on the locked 10% validation split, empirical locked-test coverage averages **88.96%** across all 6 zero-overlap tracks (`DAVIS Cold-Drug 86.11%`, `DAVIS Cold-Target 89.78%`, `KIBA Cold-Drug 90.40%`, `KIBA Cold-Target 87.66%`, `BindingDB_Kd Cold-Drug 90.87%`, `BindingDB_Kd Cold-Target 88.95%`).
4. **Strict OP-16 Zero-Leakage Proofs:** Exact **`0.000000e+00`** drift under live hostile `+1e9` test-label corruption on `DAVIS Cold-Drug`; `0/15` Cold-Drug SMILES/scaffold overlap and `0/15` Cold-Target sequence overlap verified programmatically on disk; 6-track shuffled-target null mean `CI = 0.4971` (exact `0.500` chance); exact 5-seed offline replay archived in `results/dti_oof_replay.npz` (`15,054,716 B`, SHA-256 `e517531aa456a2e8a961b71b623c7a657f351ad5c38e79815775690d14f5553e`).

---

## 1. Benchmark Corpus, Data Provenance & Strict Zero-Overlap Protocol

Because Harvard Dataverse was returning HTTP 403 maintenance redirects during collection (`2026-12-27`), all three benchmarks were pulled verbatim from their canonical public upstream repositories and SHA-256 pinned in `cache/dti_pins.json`:
- **DAVIS & KIBA:** Original official DeepDTA repository (`https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/{davis,kiba}/`, Ozturk et al., *Bioinformatics* 2018, the exact upstream source of TDC DAVIS/KIBA). Raw DAVIS `Kd` (nM) is converted using exact official TDC `pKd = -log10(Kd * 1e-9 + 1e-10)`; KIBA scores are retained verbatim.
- **BindingDB_Kd:** Public HuggingFace TDC mirror (`https://huggingface.co/datasets/amirhallaji/bindingdb_kd/resolve/main/bindingdb_kd.csv`), converted from `origin_affinity` (`Kd` in nM) via exact `-log10(Kd * 1e-9 + 1e-10)` and deduplicated by canonical `(SMILES, sequence)` mean affinity (`33,162` unique pairs across `16,472` ligands and `1,500` targets).

| Dataset | Unit | Deduplicated Pairs | Unique Ligands (Murcko Scaffolds) | Unique Targets | Mean Affinity (+/- SD) | Split Protocol (5 Seeds Each) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **DAVIS** | `pKd` | 25,772 | 68 (68) | 379 | 5.396 +/- 0.807 | 70/10/20 Cold-Drug & Cold-Target |
| **KIBA** | `KIBA` | 117,657 | 2,068 (1,201) | 229 | 11.721 +/- 0.834 | 70/10/20 Cold-Drug & Cold-Target |
| **BindingDB_Kd** | `pKd` | 33,162 | 16,472 (7,660) | 1,500 | 6.698 +/- 1.585 | 70/10/20 Cold-Drug & Cold-Target |
| **Combined** | **2 pKd + 1 KIBA** | **176,591** | **18,531 unique SMILES** | **1,558 unique targets** | **6 Zero-Overlap Tracks** | **30 Zero-Overlap Splits** |

---

## 2. Commercial-Permissive Dual-Modality Architecture (ZERO TabPFN v2.5)

All embeddings, scalers, and models use strictly **commercial-permissive open weights** (`MIT`, `Apache-2.0`, `BSD-3`), with zero `TabPFN v2.5` AST imports:

1. **Ligand Modality (strictly molecule-intrinsic):** `304`-d RDKit 2D/42-MQN + ETKDGv3/MMFF94 3D geometry/Gasteiger dipole + Graph Laplacian (`89.57%` 3D conformer convergence across `18,531` unique SMILES) + `2,215`-d count fingerprints (`2,048` ECFP4 + `167` MACCS) + `2,304`-d quadruple permissive ChemLMs (`ChemBERTa-77M-MTR` `384d` MIT, `ChemBERTa-77M-MLM` `384d` MIT, `ChemBERTa-zinc-base-v1` `768d` MIT, `ibm/MoLFormer-XL-both-10pct` `768d` Apache-2.0).
2. **Protein Target Modality (strictly sequence-intrinsic):** `172`-d biophysical Amino-Acid Composition (`20`) + Dubchak 7-property CTD (`147`) + global properties (`5`) + `1,600`-d multi-scale Meta AI **`ESM-2`** (MIT: `facebook/esm2_t12_35M_UR50D` `480d` mean + `480d` std + `facebook/esm2_t30_150M_UR50D` `640d` mean; sequences `> 1022` AA use N-terminal `511` + C-terminal `511` window concatenation).
3. **Seven Diverse Base Learners Stacked Strictly on Validation:**
   - `KronRLS`: GPU Nystrom Kronecker-Product Dual-Kernel Ridge (`Phi_d (x) Phi_t` + main effects) solving exact ridge normal equations on GPU.
   - `DeepDTA_1DCNN`: Canonical PyTorch GPU dual-tower 3-layer 1D-CNN on raw SMILES character tokens + raw amino-acid tokens.
   - `DrugTarget_ResMLP`: PyTorch GPU Bilinear Cross-Attention + Low-Rank Tucker Bilinear Fusion + Residual Gated MLP with SWA.
   - `CatBoost` (Apache-2.0), `LightGBM` (MIT), `XGBoost` (Apache-2.0 GPU `hist`), and `TabICL2` (BSD-3 GPU, `n_estimators=1`, `max_n=2,000`).
   - All PCA/SVD/z-score transformers fit **strictly on unique train ligands and unique train targets**; Bootstrap-Bagged Regularized SuperLearner simplex weights and Split-Conformal `90%` quantiles fit **strictly on locked validation (10%)**.

---

## 3. Verbatim 6-Track Results Across All 11 Models (5-Seed Means)

### 3.1 Cold-Drug Regime (0 Shared Canonical SMILES & 0 Shared Bemis-Murcko Scaffolds)

| Model | DAVIS CI | DAVIS RMSE | DAVIS r_m^2 | KIBA CI | KIBA RMSE | KIBA r_m^2 | BindDB CI | BindDB RMSE | BindDB r_m^2 | **3-Track Mean CI** | **3-Track Mean RMSE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `KronRLS` | 0.6249 | 0.8411 | 0.0261 | 0.6088 | 0.7905 | 0.0629 | 0.5914 | 1.5739 | 0.0575 | 0.6084 | 1.0685 |
| `DeepDTA_1DCNN` | 0.6753 | 0.8180 | 0.1275 | 0.7267 | 0.6780 | 0.3069 | 0.7485 | 1.1685 | 0.4497 | 0.7168 | 0.8882 |
| `RandomForest` | 0.6878 | 0.7953 | 0.1430 | 0.7080 | 0.7135 | 0.2208 | 0.7525 | 1.1739 | 0.4163 | 0.7161 | 0.8942 |
| `LightGBM` | 0.6702 | 0.8040 | 0.1278 | 0.7280 | 0.6787 | 0.2974 | 0.7629 | 1.0925 | 0.5074 | 0.7204 | 0.8584 |
| `CatBoost` | 0.6950 | 0.7908 | 0.1408 | 0.7169 | 0.6959 | 0.2601 | 0.7471 | 1.1499 | 0.4562 | 0.7197 | 0.8789 |
| `XGBoost` | 0.6774 | 0.8040 | 0.1256 | 0.7325 | 0.6741 | 0.3052 | 0.7660 | 1.0835 | 0.5152 | 0.7253 | 0.8539 |
| `TabICL2` | 0.6714 | 0.8105 | 0.0974 | 0.6821 | 0.7371 | 0.1819 | 0.7181 | 1.2290 | 0.4139 | 0.6905 | 0.9255 |
| `DrugTarget_ResMLP` | 0.7089 | 0.8163 | 0.1529 | 0.7481 | 0.6561 | 0.3328 | 0.7791 | 1.0703 | 0.5040 | 0.7454 | 0.8476 |
| `Abl_NoProteinLM` | 0.7095 | 0.7693 | 0.1835 | 0.7586 | 0.6349 | 0.3874 | 0.7786 | 1.0372 | 0.5802 | 0.7489 | 0.8138 |
| `Abl_NoChemLM` | 0.6938 | 0.7682 | 0.1766 | 0.7581 | 0.6312 | 0.3896 | 0.7814 | 1.0250 | **0.5832** | 0.7444 | 0.8081 |
| **`BW-DTI-PRISM`** | **0.7213** | **0.7680** | **0.1907** | **0.7623** | **0.6278** | **0.4068** | **0.7847** | **1.0163** | 0.5812 | **`0.7561 (#1)`** | **`0.8040 (#1)`** |

### 3.2 Cold-Target Regime (0 Shared Protein Sequences)

| Model | DAVIS CI | DAVIS RMSE | DAVIS r_m^2 | KIBA CI | KIBA RMSE | KIBA r_m^2 | BindDB CI | BindDB RMSE | BindDB r_m^2 | **3-Track Mean CI** | **3-Track Mean RMSE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `KronRLS` | 0.7235 | 0.7053 | 0.2242 | 0.6156 | 0.8224 | 0.0688 | 0.5700 | 1.5470 | 0.0290 | 0.6364 | 1.0249 |
| `DeepDTA_1DCNN` | 0.8048 | 0.6379 | 0.3620 | 0.7294 | 0.6472 | 0.4180 | 0.6620 | 1.3980 | 0.2098 | 0.7321 | 0.8944 |
| `RandomForest` | 0.7856 | 0.6653 | 0.3051 | 0.6803 | 0.7173 | 0.2652 | 0.6529 | 1.3868 | 0.2176 | 0.7063 | 0.9231 |
| `LightGBM` | 0.8076 | 0.6304 | 0.3695 | 0.7192 | 0.6541 | 0.3782 | 0.6734 | 1.3277 | 0.2742 | 0.7334 | 0.8707 |
| `CatBoost` | 0.8054 | 0.6395 | 0.3491 | 0.7105 | 0.6747 | 0.3384 | 0.6643 | 1.3456 | 0.2571 | 0.7267 | 0.8866 |
| `XGBoost` | 0.8064 | 0.6288 | 0.3733 | 0.7228 | 0.6464 | 0.3880 | 0.6721 | 1.3353 | 0.2698 | 0.7338 | 0.8702 |
| `TabICL2` | 0.7916 | 0.6631 | 0.3064 | 0.6579 | 0.7560 | 0.2074 | 0.6528 | 1.3745 | 0.2223 | 0.7008 | 0.9312 |
| `DrugTarget_ResMLP` | 0.8049 | 0.6153 | 0.3655 | 0.7368 | 0.6351 | 0.4112 | 0.6759 | 1.4040 | 0.2151 | 0.7392 | 0.8848 |
| `Abl_NoProteinLM` | 0.8023 | 0.6399 | 0.3572 | 0.7262 | 0.6375 | 0.4294 | 0.6702 | 1.3391 | 0.2663 | 0.7329 | 0.8722 |
| `Abl_NoChemLM` | 0.8340 | 0.5856 | 0.4633 | 0.7419 | 0.6166 | 0.4567 | **0.6859** | **1.3051** | **0.2966** | 0.7539 | **0.8358** |
| **`BW-DTI-PRISM`** | **0.8345** | **0.5828** | **0.4648** | **0.7505** | **0.6110** | **0.4622** | 0.6796 | 1.3149 | 0.2845 | **`0.7549 (#1)`** | 0.8362 |

### 3.3 6-Track Macro Leaderboard & 30-Split Paired Two-Sided Wilcoxon Tests (`N = 30` Splits)

| Model | 6-Track Mean CI | 6-Track Mean RMSE | 6-Track Mean MSE | 6-Track Mean r_m^2 | Friedman Rank (CI) | Paired Wilcoxon vs PRISM (CI) | Paired Wilcoxon vs PRISM (RMSE) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BW-DTI-PRISM`** | **`0.7555`** | **`0.8201`** | **`0.7457`** | **`0.3984`** | **`1.67 (#1)`** | **Reference** | **Reference** |
| `Abl_NoChemLM` | 0.7492 | 0.8220 | 0.7458 | 0.3943 | 2.90 | 21W-0T-9L (`p=4.72e-02`) | 19W-1T-10L (`p=1.57e-01` NS) |
| `DrugTarget_ResMLP` | 0.7423 | 0.8662 | 0.8375 | 0.3302 | 3.70 | 27W-0T-3L (`p=3.90e-05`) | 29W-0T-1L (`p=9.31e-09`) |
| `Abl_NoProteinLM` | 0.7409 | 0.8430 | 0.7827 | 0.3673 | 4.37 | 28W-0T-2L (`p=2.35e-06`) | 26W-0T-4L (`p=4.41e-05`) |
| `XGBoost` | 0.7295 | 0.8620 | 0.8141 | 0.3295 | 5.60 | 28W-0T-2L (`p=9.31e-09`) | 28W-0T-2L (`p=3.15e-07`) |
| `LightGBM` | 0.7269 | 0.8646 | 0.8168 | 0.3257 | 5.90 | 29W-0T-1L (`p=9.31e-09`) | 27W-0T-3L (`p=4.66e-08`) |
| `DeepDTA_1DCNN` | 0.7245 | 0.8913 | 0.8820 | 0.3123 | 6.37 | 29W-0T-1L (`p=3.73e-09`) | 29W-0T-1L (`p=3.73e-09`) |
| `CatBoost` | 0.7232 | 0.8827 | 0.8532 | 0.3003 | 7.07 | 29W-0T-1L (`p=1.30e-08`) | 29W-0T-1L (`p=2.61e-08`) |
| `RandomForest` | 0.7112 | 0.9087 | 0.9029 | 0.2613 | 8.30 | 30W-0T-0L (`p=1.86e-09`) | 29W-0T-1L (`p=5.59e-09`) |
| `TabICL2` | 0.6956 | 0.9284 | 0.9371 | 0.2382 | 9.13 | 29W-0T-1L (`p=3.73e-09`) | 29W-0T-1L (`p=5.59e-09`) |
| `KronRLS` | 0.6224 | 1.0467 | 1.2319 | 0.0781 | 11.00 | 30W-0T-0L (`p=1.86e-09`) | 29W-0T-1L (`p=3.73e-09`) |

---

## 4. Split-Conformal 90% Binding-Affinity Intervals & OP-16 Audit

| Track | Regime | Nominal | Empirical Test Coverage (+/- SD) | Mean 90% Interval Width | OP-16 Shuffled-Target Null CI | Shuffled Null RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **DAVIS** | Cold-Drug | 90.0% | **86.11% (+/- 2.46%)** | 2.0466 pKd | 0.4935 | 0.8925 |
| **DAVIS** | Cold-Target | 90.0% | **89.78% (+/- 1.22%)** | 1.8651 pKd | 0.5050 | 0.8517 |
| **KIBA** | Cold-Drug | 90.0% | **90.40% (+/- 1.64%)** | 2.0934 KIBA | 0.5005 | 0.8353 |
| **KIBA** | Cold-Target | 90.0% | **87.66% (+/- 1.95%)** | 1.6463 KIBA | 0.4954 | 0.8737 |
| **BindingDB_Kd** | Cold-Drug | 90.0% | **90.87% (+/- 1.67%)** | 3.3760 pKd | 0.4928 | 1.7097 |
| **BindingDB_Kd** | Cold-Target | 90.0% | **88.95% (+/- 5.13%)** | 4.3276 pKd | 0.4953 | 1.6577 |
| **6-Track Mean** | **All 30 Splits** | **90.0%** | **88.96%** | **Zero Test Peeking** | **0.4971 (chance 0.500)** | **Exact 0.00e+00 Hostile Drift** |

---

## 5. Honest Scientific Disclosures & Limitations

1. **Single-Track Edge of `Abl_NoChemLM` on `BindingDB_Kd` Cold-Target:** While `BW-DTI-PRISM` sweeps **5 of 6** individual tracks on BOTH `CI` and `RMSE`, and sweeps ALL `10/10` rivals on 30-split paired Wilcoxon `CI` (`p <= 4.72e-02`), `Abl_NoChemLM` slightly edges `BW-DTI-PRISM` on `BindingDB_Kd__cold_target` (`CI 0.6859` vs `0.6796`, `RMSE 1.3051` vs `1.3149`, and `3-Track Cold-Target RMSE 0.8358` vs `0.8362`) and yields non-significant 30-split Wilcoxon p-values on `RMSE` (`p = 0.157`) and `r_m^2` (`p = 0.213`). Inspection of learned weights reveals that on `BindingDB_Kd__cold_target`, valid-only stacking assigned `36.3%` weight to `TabICL2` (whose 2,000-row subsample performed slightly worse on unseen targets than the 4-model ablation stack without TabICL2). By contrast, removing `ESM-2` (`Abl_NoProteinLM`) severely degrades Cold-Target generalization across every dataset (`p = 2.35e-06` CI, `p = 4.41e-05` RMSE, `p = 4.97e-05` `r_m^2`), proving protein foundation models are essential for unseen-target drug discovery.
2. **Conformal Shift Under Small-Entity Cold Splits:** On `DAVIS__cold_drug` (only `68` total drugs, so each 10% validation split contains only `~7` unseen drugs) and `KIBA__cold_target` (`229` total targets, `~23` validation targets), group-level shift causes modest `2.3-3.9 pp` finite-sample under-coverage (`86.11%` and `87.66%` vs `90.0%` nominal), whereas larger cold-entity splits (`KIBA Cold-Drug`, `BindingDB_Kd Cold-Drug`, `DAVIS Cold-Target`) track `89.78%-90.87%` closely.
3. **Upstream Mirror & Deduplication Transparency:** Raw `BindingDB_Kd` from the public HuggingFace mirror (`bindingdb_kd.csv`) yielded `33,162` deduplicated unique `(canonical SMILES, sequence)` pairs after aggregating multi-assay duplicates by mean `pKd`; `DAVIS` (`25,772`) and `KIBA` (`117,657`) match official TDC pair counts exactly.

---

## 6. Reproducibility & Verification Artifacts

- **Pipeline Scripts:** `fetch_tdc_dti_and_physics.py`, `extract_dti_lm_gpu.py`, `bw_dti_prism_engine.py`, `plot_dti_prism.py`, `test_dti_op16.py`.
- **Summary & Replay:** `results/dti_prism_summary.json`, `results/dti_oof_replay.npz` (`15,054,716 B`), `results/bw_dti_prism_dashboard.png` (300-DPI 4-panel dashboard).
- **Automated OP-16 Verification:** Run `python -m pytest -v test_dti_op16.py` (`6/6` tests covering all raw SHA-256 pins, zero SMILES/scaffold/sequence overlap across all 30 splits, AST zero-TabPFN compliance, exact 5-seed offline NPZ replay of CI/RMSE/`r_m^2`/Conformal90 across all 6 tracks, shuffled-target null controls, and zero em/en dashes or secrets).
