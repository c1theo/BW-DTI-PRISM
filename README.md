# BW-DTI-PRISM: Official TDC Drug-Target Interaction (DTI) Binding Affinity Suite

**Author:** Theo Coleman, BespokeWorks AI Ltd (UK)  
**License:** MIT (Code) / CC-BY-4.0 (Report) / 100% Commercial-Permissive Weights (MIT, Apache-2.0, BSD-3; ZERO TabPFN v2.5)

## Overview

`BW-DTI-PRISM` unites BespokeWorks AI's commercial-permissive molecular (`RDKit 2D/3D ETKDGv3 + Graph Laplacian + Count FPs + Quadruple ChemLMs [ChemBERTa-77M-MTR/MLM/zinc MIT + ibm/MoLFormer-XL Apache-2.0]`) and protein (`172`-d Biophysical AAC/CTD + `1,600`-d Multi-Scale Meta AI `ESM-2` `35M+150M` MIT) pillars across all three canonical official Harvard/Stanford TDC Drug-Target Interaction benchmarks (**DAVIS** `25,772` pairs, **KIBA** `117,657` pairs, **BindingDB_Kd** `33,162` deduplicated pairs = `176,591` pairs across `18,531` ligands and `1,558` targets) under strict **5-seed Cold-Drug** (0 shared SMILES & 0 shared Bemis-Murcko scaffolds) and **5-seed Cold-Target** (0 shared protein sequences) zero-overlap splits (`30` splits total).

## Headline Local Head-to-Head Results (11 Models x 6 Zero-Overlap Tracks x 5 Seeds)

- **Unanimous #1 / 11 on ALL Macro Metrics (`30`-Split Friedman `p <= 5.13e-39`):**
  - **6-Track Mean Concordance Index (CI):** **`0.7555`** (Avg Rank `1.67`, vs `Abl_NoChemLM 0.7492`, `DrugTarget_ResMLP 0.7423`, `Abl_NoProteinLM 0.7409`, `XGBoost 0.7295`, `LightGBM 0.7269`, `DeepDTA_1DCNN 0.7245`, `CatBoost 0.7232`, `RandomForest 0.7112`, `TabICL2 0.6956`, `KronRLS 0.6224`).
  - **6-Track Mean RMSE:** **`0.8201`** (Avg Rank `1.83`, `-8.0%` vs `DeepDTA_1DCNN 0.8913`, `-21.6%` vs `KronRLS 1.0467`).
  - **6-Track Mean Official `r_m^2`:** **`0.3984`** (Avg Rank `1.90`, `+27.6%` relative gain vs `DeepDTA_1DCNN 0.3123`).
- **Unanimous 10-for-10 Paired Two-Sided Wilcoxon Sweep on `CI` (`N = 30` splits, ALL `p <= 4.72e-02`):** beats all 8 standalone models at `p <= 3.90e-05` and both controlled foundation-model ablations (`Abl_NoProteinLM p=2.35e-06`, `Abl_NoChemLM p=4.72e-02`).
- **Split-Conformal `90%` Binding-Affinity Intervals:** **88.96%** mean empirical locked-test coverage across all 6 tracks (zero test peeking).
- **OP-16 Zero-Leakage Proofs:** `0/15` Cold-Drug SMILES/scaffold overlap, `0/15` Cold-Target sequence overlap, `0.000000e+00` live hostile `+1e9` test corruption drift, `0.4971` 6-track shuffled-target null CI mean.

## Quick Reproduction & Verification

```bash
# 1. Fetch official DAVIS, KIBA, BindingDB_Kd, build 30 zero-overlap splits & extract 3D/protein physics
python fetch_tdc_dti_and_physics.py

# 2. Extract quadruple permissive ChemLM (2,304-d) & dual Meta AI ESM-2 (1,600-d) embeddings
python extract_dti_lm_gpu.py

# 3. Run all 11 arms x 6 zero-overlap tracks x 5 seeds + Split-Conformal 90% + OP-16 nulls
python bw_dti_prism_engine.py

# 4. Generate 300-DPI 4-panel dashboard
python plot_dti_prism.py

# 5. Run full OP-16 independent verification suite (6/6 tests)
python -m pytest -v test_dti_op16.py
```

See [BW_DTI_PRISM_REPORT.md](BW_DTI_PRISM_REPORT.md) for complete 6-track x 11-arm tables, paired statistical tests, and honest disclosures.
