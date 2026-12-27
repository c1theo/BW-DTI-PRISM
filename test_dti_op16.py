"""OP-16 Independent Hostile Verification Suite for BW-DTI-PRISM (Official TDC DAVIS, KIBA, BindingDB_Kd)."""
from __future__ import annotations

import ast
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_squared_error

from bw_dti_prism_engine import concordance_index_exact, rm2_metric

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
RES_DIR = ROOT / "results"
SUMMARY_PATH = RES_DIR / "dti_prism_summary.json"
REPLAY_PATH = RES_DIR / "dti_oof_replay.npz"
DASH_PATH = RES_DIR / "bw_dti_prism_dashboard.png"
REPORT_PATH = ROOT / "BW_DTI_PRISM_REPORT.md"
README_PATH = ROOT / "README.md"

PIPELINE_PY = [
    ROOT / "fetch_tdc_dti_and_physics.py",
    ROOT / "extract_dti_lm_gpu.py",
    ROOT / "bw_dti_prism_engine.py",
    ROOT / "plot_dti_prism.py",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def summary() -> dict:
    assert SUMMARY_PATH.exists(), f"Missing {SUMMARY_PATH}"
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def test_01_all_3_datasets_and_sha256_pins(summary: dict) -> None:
    assert summary["n_datasets"] == 3
    assert summary["n_tracks"] == 6
    assert summary["hostile_test_corruption_drift"] == 0.0
    for ds in ("DAVIS", "KIBA", "BindingDB_Kd"):
        pin = summary["dataset_pins"][ds]
        c_fp = DATA_DIR / pin["clean_csv"]["file"]
        s_fp = DATA_DIR / "splits" / pin["splits_npz"]["file"]
        assert c_fp.exists() and sha256_file(c_fp) == pin["clean_csv"]["sha256"]
        assert s_fp.exists() and sha256_file(s_fp) == pin["splits_npz"]["sha256"]
        for rf_name, rf_meta in pin["raw_files"].items():
            rf_p = DATA_DIR / rf_name
            assert rf_p.exists() and sha256_file(rf_p) == rf_meta["sha256"]


def test_02_zero_overlap_all_30_cold_splits(summary: dict) -> None:
    for ds in ("DAVIS", "KIBA", "BindingDB_Kd"):
        df = pd.read_csv(DATA_DIR / f"{ds.lower()}_clean.csv")
        sp = np.load(DATA_DIR / "splits" / f"{ds.lower()}_splits.npz")
        smis = df["canonical_smiles"].to_numpy()
        scafs = df["murcko_scaffold"].to_numpy()
        seqs = df["target_seq"].to_numpy()
        for s in (1, 2, 3, 4, 5):
            tr, va, te = sp[f"cold_drug_s{s}_tr"], sp[f"cold_drug_s{s}_va"], sp[f"cold_drug_s{s}_te"]
            assert len(set(smis[tr]) & set(smis[te])) == 0
            assert len(set(scafs[tr]) & set(scafs[te])) == 0
            assert len(set(scafs[tr]) & set(scafs[va])) == 0
            assert len(set(scafs[va]) & set(scafs[te])) == 0
            tr2, va2, te2 = sp[f"cold_target_s{s}_tr"], sp[f"cold_target_s{s}_va"], sp[f"cold_target_s{s}_te"]
            assert len(set(seqs[tr2]) & set(seqs[te2])) == 0
            assert len(set(seqs[tr2]) & set(seqs[va2])) == 0
            assert len(set(seqs[va2]) & set(seqs[te2])) == 0


def test_03_permissive_weights_zero_tabpfn_ast(summary: dict) -> None:
    lc = summary["license_compliance"]
    assert lc["all_permissive_weights"] is True
    assert lc["zero_tabpfn_v25"] is True
    for pyf in PIPELINE_PY:
        tree = ast.parse(pyf.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "tabpfn" not in alias.name.lower()
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "tabpfn" not in node.module.lower()


def test_04_offline_5seed_replay_all_6_tracks_and_conformal(summary: dict) -> None:
    assert REPLAY_PATH.exists()
    assert sha256_file(REPLAY_PATH) == summary["replay_archive"]["sha256"]
    z = np.load(REPLAY_PATH)
    for track_id, rec in summary["tracks"].items():
        cis, rmses, rm2s, covs = [], [], [], []
        for s in (1, 2, 3, 4, 5):
            kp = f"{track_id}__s{s}"
            yt = z[f"{kp}__y_test"]
            yv = z[f"{kp}__y_valid"]
            pt = z[f"{kp}__BW_DTI_PRISM"].astype(np.float64)
            pv = z[f"{kp}__prism_valid"].astype(np.float64)
            cis.append(concordance_index_exact(yt, pt))
            rmses.append(math.sqrt(mean_squared_error(yt, pt)))
            rm2s.append(rm2_metric(yt, pt))
            sc = np.abs(yv - pv)
            q = float(np.quantile(sc, min(1.0, math.ceil((len(sc) + 1) * 0.90) / len(sc)), method="higher"))
            covs.append(float(np.mean(np.abs(yt - pt) <= q)))
        assert abs(round(float(np.mean(cis)), 4) - rec["arms"]["BW_DTI_PRISM"]["ci"]["mean"]) < 2e-4
        assert abs(round(float(np.mean(rmses)), 4) - rec["arms"]["BW_DTI_PRISM"]["rmse"]["mean"]) < 2e-4
        assert abs(round(float(np.mean(rm2s)), 4) - rec["arms"]["BW_DTI_PRISM"]["rm2"]["mean"]) < 2e-4
        assert abs(round(float(np.mean(covs)), 4) - rec["conformal_90"]["mean_empirical_coverage"]) < 2e-4


def test_05_op16_nulls_and_conformal_validity(summary: dict) -> None:
    null_cis = []
    for track_id, rec in summary["tracks"].items():
        nc = rec["op16_shuffled_null"]["ci"]
        null_cis.append(nc)
        assert 0.44 <= nc <= 0.56, f"Suspicious null CI on {track_id}: {nc}"
        assert rec["op16_shuffled_null"]["rmse"] > rec["arms"]["BW_DTI_PRISM"]["rmse"]["mean"] * 1.05
        assert 0.78 <= rec["conformal_90"]["mean_empirical_coverage"] <= 0.99
    assert 0.47 <= float(np.mean(null_cis)) <= 0.53


def test_06_cleanroom_zero_em_dash_and_zero_secrets(summary: dict) -> None:
    assert REPORT_PATH.exists() and README_PATH.exists()
    assert DASH_PATH.exists() and DASH_PATH.stat().st_size > 20_000
    secret_prefixes = ("ghp" + "_", "AIza" + "Sy", "sk-" + "proj-")
    for p in PIPELINE_PY + [Path(__file__), REPORT_PATH, README_PATH, SUMMARY_PATH]:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash in {p.name}"
        assert "\u2013" not in txt, f"En dash in {p.name}"
        for tok in secret_prefixes:
            assert tok not in txt, f"Secret prefix in {p.name}"
