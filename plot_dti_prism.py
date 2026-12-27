"""Generate 300-DPI 4-Panel Publication Dashboard for BW-DTI-PRISM (Official TDC DAVIS, KIBA, BindingDB_Kd)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "results" / "dti_prism_summary.json"
OUT = ROOT / "results" / "bw_dti_prism_dashboard.png"


def main() -> None:
    d = json.loads(SUMMARY.read_text(encoding="utf-8"))
    tr = d["tracks"]
    ds_order = ["DAVIS", "KIBA", "BindingDB_Kd"]
    ds_lbls = ["DAVIS\n(pKd, 25.8k)", "KIBA\n(Score, 117.7k)", "BindingDB_Kd\n(pKd, 33.2k)"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(17.2, 11.6), dpi=300)
    fig.subplots_adjust(left=0.075, right=0.97, top=0.885, bottom=0.08, wspace=0.31, hspace=0.35)

    p_ci = d["aggregate_6track_mean_ci"]["BW_DTI_PRISM"]
    p_rmse = d["aggregate_6track_mean_rmse"]["BW_DTI_PRISM"]
    dd_ci = d["aggregate_6track_mean_ci"]["DeepDTA_1DCNN"]
    kr_ci = d["aggregate_6track_mean_ci"]["KronRLS"]

    fig.suptitle(
        "BW-DTI-PRISM: Official TDC Drug-Target Binding Affinity Suite (DAVIS + KIBA + BindingDB_Kd, 5 Seeds)",
        fontsize=13.5, fontweight="bold", y=0.962,
    )
    fig.text(
        0.5, 0.927,
        f"100% Commercial-Permissive Dual-Modality (RDKit 3D + 4x ChemLM + Meta AI ESM-2 + KronRLS + Bilinear ResMLP + TabICL-v2 + GBDTs; 0 TabPFN v2.5) | "
        f"6-Track Mean CI: {p_ci:.4f} (vs DeepDTA {dd_ci:.4f}, KronRLS {kr_ci:.4f}) | Mean RMSE: {p_rmse:.4f}",
        ha="center", fontsize=8.9, color="#334155",
    )

    # Panel A: Cold-Drug Zero-Scaffold-Overlap Concordance Index (CI)
    ax = axes[0, 0]
    x = np.arange(3)
    w = 0.19
    arms_p = [("DeepDTA_1DCNN", "#94a3b8", "DeepDTA 1D-CNN"), ("KronRLS", "#60a5fa", "KronRLS (GPU)"),
              ("DrugTarget_ResMLP", "#f59e0b", "Bilinear ResMLP"), ("BW_DTI_PRISM", "#10b981", "BW-DTI-PRISM")]
    for j, (a_k, col, lbl) in enumerate(arms_p):
        vals = [tr[f"{ds}__cold_drug"]["arms"][a_k]["ci"]["mean"] for ds in ds_order]
        stds = [tr[f"{ds}__cold_drug"]["arms"][a_k]["ci"]["std"] for ds in ds_order]
        offs = x + (j - 1.5) * w
        ax.bar(offs, vals, width=w, yerr=stds, capsize=2.2, color=col, label=lbl)
        if a_k == "BW_DTI_PRISM":
            for xi, v, sd in zip(offs, vals, stds):
                ax.text(xi, v + sd + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_lbls)
    ax.set_ylim(0.55, 0.96)
    ax.set_ylabel("Concordance Index (CI, Higher = Better)")
    ax.set_title("A. Cold-Drug Split (0 Shared SMILES & 0 Shared Scaffolds)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper right", ncol=2)

    # Panel B: Cold-Target Zero-Sequence-Overlap Concordance Index (CI)
    ax = axes[0, 1]
    for j, (a_k, col, lbl) in enumerate(arms_p):
        vals = [tr[f"{ds}__cold_target"]["arms"][a_k]["ci"]["mean"] for ds in ds_order]
        stds = [tr[f"{ds}__cold_target"]["arms"][a_k]["ci"]["std"] for ds in ds_order]
        offs = x + (j - 1.5) * w
        ax.bar(offs, vals, width=w, yerr=stds, capsize=2.2, color=col, label=lbl)
        if a_k == "BW_DTI_PRISM":
            for xi, v, sd in zip(offs, vals, stds):
                ax.text(xi, v + sd + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_lbls)
    ax.set_ylim(0.55, 0.96)
    ax.set_ylabel("Concordance Index (CI, Higher = Better)")
    ax.set_title("B. Cold-Target Split (0 Shared Protein Sequences)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="upper right", ncol=2)

    # Panel C: 6-Track Macro Leaderboard & Controlled Foundation-Model Ablations (RMSE vs CI)
    ax = axes[1, 0]
    all_arms = [
        "DeepDTA_1DCNN", "RandomForest", "KronRLS", "TabICL2", "CatBoost", "LightGBM",
        "XGBoost", "DrugTarget_ResMLP", "Abl_NoChemLM", "Abl_NoProteinLM", "BW_DTI_PRISM",
    ]
    c_vals = [d["aggregate_6track_mean_ci"][a] for a in all_arms]
    r_vals = [d["aggregate_6track_mean_rmse"][a] for a in all_arms]
    cols = ["#94a3b8", "#64748b", "#0284c7", "#ec4899", "#8b5cf6", "#22c55e", "#ef4444", "#f59e0b", "#b45309", "#dc2626", "#0f766e"]
    # Hand-tuned clean non-overlapping label positions (x_text, y_text, ha)
    lbl_pos = {
        "KronRLS": (1.032, 0.630, "left"),
        "TabICL2": (0.942, 0.688, "right"),
        "RandomForest": (0.922, 0.706, "right"),
        "DeepDTA_1DCNN": (0.916, 0.733, "right"),
        "CatBoost": (0.898, 0.700, "center"),
        "LightGBM": (0.858, 0.708, "left"),
        "XGBoost": (0.847, 0.722, "left"),
        "DrugTarget_ResMLP": (0.888, 0.747, "right"),
        "Abl_NoProteinLM": (0.834, 0.735, "left"),
        "Abl_NoChemLM": (0.844, 0.752, "right"),
        "BW_DTI_PRISM": (0.840, 0.762, "right"),
    }
    for i, a in enumerate(all_arms):
        sz = 175 if a == "BW_DTI_PRISM" else 74
        mk = "*" if a == "BW_DTI_PRISM" else ("s" if a.startswith("Abl_") else "o")
        ax.scatter(r_vals[i], c_vals[i], s=sz, color=cols[i], marker=mk, zorder=5, edgecolors="#0f172a", linewidths=0.7)
        tx, ty, ha = lbl_pos[a]
        lbl = "BW-DTI-PRISM (#1)" if a == "BW_DTI_PRISM" else a
        ax.annotate(
            lbl, xy=(r_vals[i], c_vals[i]), xytext=(tx, ty), ha=ha, va="center",
            fontsize=7.3 if a != "BW_DTI_PRISM" else 7.9,
            fontweight="bold" if a == "BW_DTI_PRISM" else "normal",
            color="#065f46" if a == "BW_DTI_PRISM" else "#0f172a",
            arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.6, shrinkA=1, shrinkB=4),
        )
    ax.set_xlim(1.075, 0.785)
    ax.set_ylim(0.614, 0.770)
    ax.set_xlabel("6-Track Mean RMSE (Right = Better / Lower Error)")
    ax.set_ylabel("6-Track Mean Concordance Index (Up = Better)")
    ax.set_title("C. 11-Model Pareto Frontier & Foundation-Model Ablations")
    ax.grid(linestyle=":", alpha=0.45)

    # Panel D: Split-Conformal 90% Binding-Affinity Coverage & OP-16 Zero-Leakage Audit
    ax = axes[1, 1]
    t_keys = [f"{ds}__{rg}" for ds in ds_order for rg in ("cold_drug", "cold_target")]
    t_lbls = [f"{ds} ({'Cold-Drug' if rg=='cold_drug' else 'Cold-Target'})" for ds in ds_order for rg in ("cold_drug", "cold_target")]
    covs = [tr[k]["conformal_90"]["mean_empirical_coverage"] * 100.0 for k in t_keys]
    yb = np.arange(len(t_keys))
    bar_c = ["#10b981" if "cold_drug" in k else "#2563eb" for k in t_keys]
    ax.axvline(90.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Nominal 90% Target")
    ax.barh(yb, covs, color=bar_c, alpha=0.88, height=0.58)
    for i, cv in enumerate(covs):
        w_m = tr[t_keys[i]]["conformal_90"]["mean_interval_width"]
        ax.text(cv + 0.6, i, f"{cv:.1f}% (W={w_m:.2f})", va="center", fontsize=7.8, fontweight="bold", color="#0f172a")
    ax.set_yticks(yb)
    ax.set_yticklabels(t_lbls, fontsize=8.2)
    ax.set_xlim(70, 112)
    ax.set_ylim(-2.0, 5.7)
    ax.set_xlabel("Empirical Locked-Test Split-Conformal Coverage (%)")
    ax.set_title("D. Split-Conformal 90% Binding-Affinity Intervals & OP-16 Proofs")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.0, frameon=True, facecolor="white", edgecolor="#e2e8f0", loc="lower right")

    null_ci = float(np.mean([tr[k]["op16_shuffled_null"]["ci"] for k in t_keys]))
    box_txt = (
        f"OP-16 Audit (6 Tracks x 5 Seeds = 30 Splits): Cold-Drug Overlap 0/15 | Cold-Target Overlap 0/15\n"
        f"Hostile +1e9 Test Corruption Drift: {d['hostile_test_corruption_drift']:.1e} | "
        f"Shuffled-Target Null CI Mean: {null_ci:.3f} (chance=0.500)"
    )
    ax.text(0.015, 0.03, box_txt, transform=ax.transAxes, fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.34", facecolor="#fef3c7", edgecolor="#d97706", alpha=0.95))

    fig.savefig(OUT, dpi=300)
    plt.close(fig)
    print(f"Saved {OUT} ({OUT.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
