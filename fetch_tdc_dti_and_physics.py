"""Download ALL 3 Official Harvard/Stanford TDC Drug-Target Interaction (DTI) Binding Affinity
Benchmarks (DAVIS, KIBA, BindingDB_Kd), pin raw SHA-256 digests, build strict 5-seed
Cold-Drug (0 shared canonical SMILES & 0 shared Bemis-Murcko scaffolds) AND Cold-Target
(0 shared protein sequences) splits, and extract strictly intrinsic:
  - Ligand features (RDKit BSD-3): 304-d 2D/42-MQN + ETKDGv3/MMFF94 3D geometry/dipole
    + Graph Laplacian + 2,215-d count FPs (2048 ECFP4 + 167 MACCS)
  - Protein target features (clean-room BSD-3/MIT): 172-d Amino-Acid Composition (20),
    Physicochemical Group Composition/Transition/Distribution (CTD: 21+21+105),
    and 5 global sequence/biophysical properties (log-len, MW, charge, hydropathy, aromaticity).

100% Commercial-Permissive Weights (ZERO TabPFN v2.5!).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, Descriptors3D, MACCSkeys, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / "cache"
SPLITS_DIR = DATA_DIR / "splits"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

DESC_FUNCS = [(name, fn) for name, fn in Descriptors._descList if name != "Ipc"]
AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
AA_SET = set(AA_LIST)

# Standard Dubchak 7-property 3-group CTD definitions (Composition 21 + Transition 21 + Distribution 105 = 147)
CTD_GROUPS = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "norm_vdw_vol": ("GASTPD", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "sec_struct": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_acc": ("ALFCGIVW", "RKQEND", "MPSTHY"),
}
KD_HYDRO = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
AA_MW = {
    "A": 89.1, "C": 121.2, "D": 133.1, "E": 147.1, "F": 165.2, "G": 75.1, "H": 155.2, "I": 131.2, "K": 146.2, "L": 131.2,
    "M": 149.2, "N": 132.1, "P": 115.1, "Q": 146.2, "R": 174.2, "S": 105.1, "T": 119.1, "V": 117.1, "W": 204.2, "Y": 181.2,
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_seq(seq: str) -> str:
    return "".join(ch for ch in str(seq).strip().upper() if ch.isalpha())


def canonicalize_and_scaffold(smi: str) -> Tuple[str | None, str | None]:
    if not isinstance(smi, str) or not smi.strip():
        return None, None
    mol = Chem.MolFromSmiles(smi.strip())
    if mol is None:
        return None, None
    can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaf = ""
    if not scaf:
        scaf = f"ACYCLIC::{can}"
    return can, scaf


def featurize_protein(seq: str) -> np.ndarray:
    """Strictly sequence-intrinsic 172-d protein biophysical descriptor:
    20 AAC + 147 CTD (7 properties x [3 C + 3 T + 15 D]) + 5 global properties = 172-d.
    """
    s = "".join(ch for ch in seq if ch in AA_SET)
    n = len(s)
    out = np.zeros(172, dtype=np.float32)
    if n == 0:
        return out
    # 1. AAC (20)
    idx = 0
    for aa in AA_LIST:
        out[idx] = s.count(aa) / n
        idx += 1
    # 2. CTD (7 x 21 = 147)
    for prop_name in sorted(CTD_GROUPS.keys()):
        g1, g2, g3 = CTD_GROUPS[prop_name]
        gmap = {}
        for ch in g1:
            gmap[ch] = 0
        for ch in g2:
            gmap[ch] = 1
        for ch in g3:
            gmap[ch] = 2
        codes = [gmap.get(ch, 1) for ch in s]
        # Composition (3)
        pos_lists = [[], [], []]
        for pi, c in enumerate(codes):
            pos_lists[c].append(pi + 1)
        for c in range(3):
            out[idx] = len(pos_lists[c]) / n
            idx += 1
        # Transition (3: 0-1, 0-2, 1-2)
        t01 = t02 = t12 = 0
        if n > 1:
            for k in range(n - 1):
                a, b = codes[k], codes[k + 1]
                if a != b:
                    lo, hi = (a, b) if a < b else (b, a)
                    if lo == 0 and hi == 1:
                        t01 += 1
                    elif lo == 0 and hi == 2:
                        t02 += 1
                    else:
                        t12 += 1
            denom = float(n - 1)
            out[idx], out[idx + 1], out[idx + 2] = t01 / denom, t02 / denom, t12 / denom
        idx += 3
        # Distribution (3 groups x 5 percentiles: first, 25%, 50%, 75%, 100%)
        for c in range(3):
            pl = pos_lists[c]
            m = len(pl)
            if m > 0:
                for q in (0.0, 0.25, 0.50, 0.75, 1.0):
                    qi = min(m - 1, max(0, int(round(q * (m - 1)))))
                    out[idx] = pl[qi] / n
                    idx += 1
            else:
                idx += 5
    # 3. 5 global biophysical scalars
    out[idx] = math.log1p(n)
    out[idx + 1] = float(np.mean([AA_MW[ch] for ch in s])) / 150.0
    out[idx + 2] = (s.count("K") + s.count("R") - s.count("D") - s.count("E")) / n
    out[idx + 3] = float(np.mean([KD_HYDRO[ch] for ch in s]))
    out[idx + 4] = (s.count("F") + s.count("W") + s.count("Y")) / n
    return out


def _featurize_ligand_chunk(smiles_list: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(smiles_list)
    n2d = len(DESC_FUNCS) + 42
    d2d = np.zeros((n, n2d), dtype=np.float32)
    d3d = np.zeros((n, 46), dtype=np.float32)
    v3d = np.zeros(n, dtype=np.uint8)
    fp_all = np.zeros((n, 2215), dtype=np.uint8)  # 2048 ECFP4 + 167 MACCS

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        row2 = []
        for _, fn in DESC_FUNCS:
            try:
                val = float(fn(mol))
                if not np.isfinite(val):
                    val = 0.0
                val = max(-1e6, min(1e6, val))
            except Exception:
                val = 0.0
            row2.append(val)
        try:
            mqn = [float(x) for x in rdMolDescriptors.MQNs_(mol)]
        except Exception:
            mqn = [0.0] * 42
        d2d[i] = np.array(row2 + mqn, dtype=np.float32)

        # Count ECFP4 + MACCS
        try:
            bv = rdMolDescriptors.GetHashedMorganFingerprint(mol, 2, nBits=2048)
            for k, v in bv.GetNonzeroElements().items():
                fp_all[i, k] = min(255, int(v))
        except Exception:
            pass
        try:
            mb = MACCSkeys.GenMACCSKeys(mol)
            arr = np.zeros(167, dtype=np.int8)
            DataStructs.ConvertToNumpyArray(mb, arr)
            fp_all[i, 2048:] = arr.astype(np.uint8)
        except Exception:
            pass

        # Spectral Graph Laplacian (12 features)
        spec = np.zeros(12, dtype=np.float32)
        try:
            A = Chem.GetAdjacencyMatrix(mol).astype(np.float64)
            na = A.shape[0]
            if na >= 2:
                deg = A.sum(axis=1)
                inv_sq = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
                L = np.eye(na) - (inv_sq[:, None] * A * inv_sq[None, :])
                ev = np.sort(np.linalg.eigvalsh(L))
                spec[0] = float(ev[1]) if na >= 2 else 0.0
                spec[1] = float(ev[min(2, na - 1)])
                spec[2] = float(ev[-1])
                spec[3] = float(np.mean(ev))
                spec[4] = float(np.std(ev))
                spec[5] = float(np.sum(ev > 1.5) / na)
                spec[6] = float(np.sum(np.abs(ev - 1.0) < 0.05) / na)
                spec[7] = float(np.sum(ev ** 2) / na)
                spec[8] = float(np.sum(deg ** 2) / na)
                spec[9] = float(np.max(deg))
                spec[10] = float(np.mean(deg))
                spec[11] = float(na)
        except Exception:
            pass

        # ETKDGv3/MMFF94 3D geometry + Gasteiger dipole (34 features)
        g3d = np.zeros(34, dtype=np.float32)
        try:
            ri = mol.GetRingInfo()
            max_ring = max((len(r) for r in ri.AtomRings()), default=0)
            has_metal = any(a.GetAtomicNum() not in (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53) for a in mol.GetAtoms())
            if mol.GetNumAtoms() <= 70 and max_ring <= 14 and not has_metal:
                m3 = Chem.AddHs(mol)
                params = AllChem.ETKDGv3()
                params.randomSeed = 42
                params.maxIterations = 25
                params.useRandomCoords = True
                res = AllChem.EmbedMolecule(m3, params)
                if res == 0:
                    e_mmff = 0.0
                    try:
                        if AllChem.MMFFHasAllMoleculeParams(m3):
                            props = AllChem.MMFFGetMoleculeProperties(m3)
                            ff = AllChem.MMFFGetMoleculeForceField(m3, props)
                            if ff is not None:
                                ff.Minimize(maxIts=30)
                                e_mmff = float(ff.CalcEnergy())
                    except Exception:
                        pass
                    m_noH = Chem.RemoveHs(m3)
                    vals3 = [
                        Descriptors3D.Asphericity(m_noH), Descriptors3D.Eccentricity(m_noH),
                        Descriptors3D.InertialShapeFactor(m_noH), Descriptors3D.NPR1(m_noH),
                        Descriptors3D.NPR2(m_noH), Descriptors3D.PMI1(m_noH),
                        Descriptors3D.PMI2(m_noH), Descriptors3D.PMI3(m_noH),
                        Descriptors3D.RadiusOfGyration(m_noH), Descriptors3D.SpherocityIndex(m_noH),
                        rdMolDescriptors.CalcPBF(m_noH), e_mmff,
                    ]
                    conf = m_noH.GetConformer()
                    coords = np.array([list(conf.GetAtomPosition(k)) for k in range(m_noH.GetNumAtoms())], dtype=np.float64)
                    if len(coords) >= 2:
                        spans = coords.max(axis=0) - coords.min(axis=0)
                        spans_s = np.sort(spans)[::-1]
                        dmat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
                        tri = dmat[np.triu_indices(len(coords), 1)]
                        vals3 += [
                            float(spans_s[0]), float(spans_s[1]), float(spans_s[2]),
                            float(spans_s[0] / max(spans_s[2], 1e-4)), float(np.prod(spans_s + 0.5)),
                            float(np.max(tri)), float(np.mean(tri)), float(np.std(tri)),
                            float(np.quantile(tri, 0.25)), float(np.quantile(tri, 0.75)),
                        ]
                    else:
                        vals3 += [0.0] * 10
                    # Gasteiger electrostatic dipole + charge moments (12)
                    try:
                        AllChem.ComputeGasteigerCharges(m_noH)
                        qs = np.array([float(a.GetProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") else 0.0 for a in m_noH.GetAtoms()])
                        qs = np.nan_to_num(qs, nan=0.0, posinf=0.0, neginf=0.0)
                        qs = np.clip(qs, -3.0, 3.0)
                        dip_vec = (qs[:, None] * (coords - coords.mean(axis=0, keepdims=True))).sum(axis=0)
                        dip_mag = float(np.linalg.norm(dip_vec))
                        vals3 += [
                            dip_mag, float(np.max(qs)), float(np.min(qs)), float(np.std(qs)),
                            float(np.mean(np.abs(qs))), float(np.sum(qs[qs > 0])), float(np.sum(qs[qs < 0])),
                            float(np.sum(qs ** 2)), float(np.quantile(qs, 0.1)), float(np.quantile(qs, 0.9)),
                            float(np.abs(dip_vec[0])), float(np.abs(dip_vec[1])),
                        ]
                    except Exception:
                        vals3 += [0.0] * 12
                    vals3 = [0.0 if not np.isfinite(x) else max(-1e6, min(1e6, float(x))) for x in vals3[:34]]
                    g3d[: len(vals3)] = np.array(vals3, dtype=np.float32)
                    v3d[i] = 1
        except Exception:
            pass
        d3d[i] = np.concatenate([g3d, spec])
    return d2d, d3d, v3d, fp_all


def build_group_5seed_splits(groups: np.ndarray, seeds: List[int] = [1, 2, 3, 4, 5], frac_tr: float = 0.70, frac_va: float = 0.10) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Strict 5-seed zero-group-overlap 70/10/20 splits (for Cold-Drug by Murcko scaffold,
    or Cold-Target by unique protein sequence). Guarantees ZERO group overlap across train/valid/test!
    """
    g_to_idx: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        g_to_idx.setdefault(str(g), []).append(i)
    uniq_g = sorted(g_to_idx.keys())
    n = len(groups)
    tr_cut = int(frac_tr * n)
    va_cut = int(frac_va * n)
    out = {}
    for s in seeds:
        rng = np.random.RandomState(202600 + s * 17)
        perm = list(uniq_g)
        rng.shuffle(perm)
        tr_i, va_i, te_i = [], [], []
        for g in perm:
            idxs = g_to_idx[g]
            if len(tr_i) < tr_cut:
                tr_i.extend(idxs)
            elif len(va_i) < va_cut:
                va_i.extend(idxs)
            else:
                te_i.extend(idxs)
        tr_a, va_a, te_a = np.array(tr_i, dtype=np.int32), np.array(va_i, dtype=np.int32), np.array(te_i, dtype=np.int32)
        s_tr, s_va, s_te = set(groups[tr_a]), set(groups[va_a]), set(groups[te_a])
        assert len(s_tr & s_va) == 0 and len(s_tr & s_te) == 0 and len(s_va & s_te) == 0
        out[s] = (tr_a, va_a, te_a)
    return out


def download_url(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 100:
        return
    import requests
    r = requests.get(url, stream=True, timeout=180)
    r.raise_for_status()
    with open(dst, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            if chunk:
                f.write(chunk)


def load_deepdta_dataset(ds_lower: str) -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Download original official DeepDTA (Ozturk et al., Bioinformatics 2018) DAVIS or KIBA files
    (the exact upstream source of TDC DAVIS/KIBA) and SHA-256 pin all 3 raw files."""
    import pickle
    from collections import OrderedDict

    base = f"https://raw.githubusercontent.com/hkmztrk/DeepDTA/master/data/{ds_lower}"
    f_lig = DATA_DIR / f"{ds_lower}_ligands_can.txt"
    f_pro = DATA_DIR / f"{ds_lower}_proteins.txt"
    f_y = DATA_DIR / f"{ds_lower}_Y.pkl"
    download_url(f"{base}/ligands_can.txt", f_lig)
    download_url(f"{base}/proteins.txt", f_pro)
    download_url(f"{base}/Y", f_y)

    raw_pins = {
        f_lig.name: {"source": f"{base}/ligands_can.txt", "bytes": f_lig.stat().st_size, "sha256": sha256_file(f_lig)},
        f_pro.name: {"source": f"{base}/proteins.txt", "bytes": f_pro.stat().st_size, "sha256": sha256_file(f_pro)},
        f_y.name: {"source": f"{base}/Y", "bytes": f_y.stat().st_size, "sha256": sha256_file(f_y)},
    }
    ligs = json.loads(f_lig.read_text(encoding="utf-8"), object_pairs_hook=OrderedDict)
    prots = json.loads(f_pro.read_text(encoding="utf-8"), object_pairs_hook=OrderedDict)
    with open(f_y, "rb") as f:
        Y_mat = pickle.load(f, encoding="latin1")
    lig_list = list(ligs.values())
    prot_list = list(prots.values())
    rows, cols = np.where(~np.isnan(Y_mat))
    df = pd.DataFrame({
        "Drug": [lig_list[r] for r in rows],
        "Target": [prot_list[c] for c in cols],
        "Y": Y_mat[rows, cols].astype(np.float64),
    })
    return df, raw_pins


def load_bindingdb_kd() -> Tuple[pd.DataFrame, Dict[str, dict]]:
    """Download official TDC BindingDB_Kd CSV mirror from HuggingFace and SHA-256 pin."""
    url = "https://huggingface.co/datasets/amirhallaji/bindingdb_kd/resolve/main/bindingdb_kd.csv"
    raw_fp = DATA_DIR / "bindingdb_kd.csv"
    download_url(url, raw_fp)
    raw_pins = {raw_fp.name: {"source": url, "bytes": raw_fp.stat().st_size, "sha256": sha256_file(raw_fp)}}
    df = pd.read_csv(raw_fp)
    col_map = {}
    for c in df.columns:
        cl = c.strip().lower()
        if cl in ("x1", "drug", "smiles", "ligand", "drug_smiles", "molecule sequence"):
            col_map[c] = "Drug"
        elif cl in ("x2", "target", "protein", "sequence", "target_seq", "target_sequence", "protein sequence"):
            col_map[c] = "Target"
        elif cl in ("y", "affinity", "label", "kd", "origin_affinity"):
            col_map[c] = "Y"
    df = df.rename(columns=col_map)
    return df[["Drug", "Target", "Y"]].copy(), raw_pins


def main() -> None:
    t0 = time.time()

    specs = [
        ("DAVIS", "deepdta_davis", True, "pKd"),
        ("KIBA", "deepdta_kiba", False, "KIBA"),
        ("BindingDB_Kd", "hf_bindingdb_kd", True, "pKd"),
    ]

    pins: Dict[str, dict] = {}
    all_smiles = set()
    all_targets = set()
    can_to_scaf: Dict[str, str] = {}

    for ds_key, loader_key, do_log, y_unit in specs:
        print(f"[DTI] Fetching official {ds_key} ({loader_key})...", flush=True)
        if loader_key == "deepdta_davis":
            df, raw_pins = load_deepdta_dataset("davis")
        elif loader_key == "deepdta_kiba":
            df, raw_pins = load_deepdta_dataset("kiba")
        else:
            df, raw_pins = load_bindingdb_kd()

        df = df[["Drug", "Target", "Y"]].dropna().copy()
        df["Y"] = pd.to_numeric(df["Y"], errors="coerce")
        df = df[np.isfinite(df["Y"])].copy()
        if do_log:
            # Exact official PyTDC / DeepDTA pKd conversion if raw Y is in nM (median > 20)
            if float(np.median(df["Y"])) > 20.0:
                df = df[df["Y"] > 0].copy()
                df["Y"] = -np.log10(df["Y"].to_numpy(dtype=np.float64) * 1e-9 + 1e-10)
            else:
                print(f"    [DTI] {ds_key} already on pKd scale (median={np.median(df['Y']):.3f})", flush=True)

        smi_cache: Dict[str, Tuple[str | None, str | None]] = {}
        cans, scafs, tseqs = [], [], []
        for smi, seq in zip(df["Drug"], df["Target"]):
            if smi not in smi_cache:
                smi_cache[smi] = canonicalize_and_scaffold(smi)
            c, sc = smi_cache[smi]
            cans.append(c)
            scafs.append(sc)
            tseqs.append(clean_seq(seq))
        df["canonical_smiles"] = cans
        df["murcko_scaffold"] = scafs
        df["target_seq"] = tseqs
        df = df[df["canonical_smiles"].notna() & (df["target_seq"].str.len() >= 10)].copy()

        # Deduplicate exact (canonical_smiles, target_seq) pairs by mean affinity (strictly deterministic)
        df = df.groupby(["canonical_smiles", "murcko_scaffold", "target_seq"], as_index=False)["Y"].mean()
        df = df.sort_values(["canonical_smiles", "target_seq"]).reset_index(drop=True)

        clean_csv = DATA_DIR / f"{ds_key.lower()}_clean.csv"
        df.to_csv(clean_csv, index=False)

        for c, sc in zip(df["canonical_smiles"], df["murcko_scaffold"]):
            all_smiles.add(c)
            can_to_scaf[c] = sc
        for sq in df["target_seq"]:
            all_targets.add(sq)

        # Build & save strict 5-seed Cold-Drug (scaffold-disjoint) and Cold-Target (sequence-disjoint) splits!
        cd_splits = build_group_5seed_splits(df["murcko_scaffold"].to_numpy())
        ct_splits = build_group_5seed_splits(df["target_seq"].to_numpy())

        split_payload = {}
        for s in (1, 2, 3, 4, 5):
            # Also verify ZERO canonical SMILES overlap in Cold-Drug
            tr_d, va_d, te_d = cd_splits[s]
            cs = df["canonical_smiles"].to_numpy()
            assert len(set(cs[tr_d]) & set(cs[te_d])) == 0 and len(set(cs[tr_d]) & set(cs[va_d])) == 0 and len(set(cs[va_d]) & set(cs[te_d])) == 0
            split_payload[f"cold_drug_s{s}_tr"] = tr_d
            split_payload[f"cold_drug_s{s}_va"] = va_d
            split_payload[f"cold_drug_s{s}_te"] = te_d
            tr_t, va_t, te_t = ct_splits[s]
            split_payload[f"cold_target_s{s}_tr"] = tr_t
            split_payload[f"cold_target_s{s}_va"] = va_t
            split_payload[f"cold_target_s{s}_te"] = te_t
        split_npz = SPLITS_DIR / f"{ds_key.lower()}_splits.npz"
        np.savez_compressed(split_npz, **split_payload)

        pins[ds_key] = {
            "tdc_name": ds_key,
            "source_loader": loader_key,
            "y_unit": y_unit,
            "log_converted": do_log,
            "n_pairs": int(len(df)),
            "n_unique_drugs": int(df["canonical_smiles"].nunique()),
            "n_unique_scaffolds": int(df["murcko_scaffold"].nunique()),
            "n_unique_targets": int(df["target_seq"].nunique()),
            "y_mean": round(float(df["Y"].mean()), 4),
            "y_std": round(float(df["Y"].std()), 4),
            "raw_files": raw_pins,
            "clean_csv": {"file": clean_csv.name, "bytes": clean_csv.stat().st_size, "sha256": sha256_file(clean_csv)},
            "splits_npz": {"file": split_npz.name, "bytes": split_npz.stat().st_size, "sha256": sha256_file(split_npz)},
        }
        print(
            f"[DTI] {ds_key:12s}: pairs={len(df):6d} | drugs={df['canonical_smiles'].nunique():5d} "
            f"(scafs={df['murcko_scaffold'].nunique():5d}) | targets={df['target_seq'].nunique():4d} | "
            f"Y={df['Y'].mean():.3f}+/-{df['Y'].std():.3f} ({y_unit})",
            flush=True,
        )

    uniq_smiles = sorted(all_smiles)
    uniq_targets = sorted(all_targets)
    (CACHE_DIR / "unique_smiles.txt").write_text("\n".join(uniq_smiles) + "\n", encoding="utf-8")
    (CACHE_DIR / "unique_targets.txt").write_text("\n".join(uniq_targets) + "\n", encoding="utf-8")
    (CACHE_DIR / "dti_pins.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
    print(f"[DTI] Total unique canonical SMILES={len(uniq_smiles)} | unique targets={len(uniq_targets)}", flush=True)

    # Extract 172-d Protein Biophysical / AAC / CTD descriptors
    t_p = time.time()
    prot_phys = np.vstack([featurize_protein(sq) for sq in uniq_targets]).astype(np.float32)
    np.savez_compressed(CACHE_DIR / "dti_protein_phys.npz", prot_phys=prot_phys)
    print(f"[DTI] Protein 172-d physics extracted in {time.time()-t_p:.1f}s -> {prot_phys.shape}", flush=True)

    # Extract Ligand 304-d RDKit 2D/3D ETKDGv3/Spectral + 2,215-d Count FPs in parallel
    t_l = time.time()
    n_workers = max(1, min(6, (os.cpu_count() or 4) // 2))
    chunks = [uniq_smiles[i : i + 250] for i in range(0, len(uniq_smiles), 250)]
    d2_l, d3_l, v3_l, fp_l = [], [], [], []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for c_idx, (d2, d3, v3, fp) in enumerate(ex.map(_featurize_ligand_chunk, chunks), 1):
            d2_l.append(d2)
            d3_l.append(d3)
            v3_l.append(v3)
            fp_l.append(fp)
            if c_idx % 10 == 0 or c_idx == len(chunks):
                print(f"    [Ligands] chunk {c_idx}/{len(chunks)} ({time.time()-t_l:.1f}s)", flush=True)
    desc2d = np.vstack(d2_l)
    desc3d = np.vstack(d3_l)
    valid_3d = np.concatenate(v3_l)
    fp_all = np.vstack(fp_l)
    np.savez_compressed(
        CACHE_DIR / "dti_ligand_physics.npz",
        desc2d=desc2d, desc3d=desc3d, valid_3d=valid_3d, fp_all=fp_all,
    )
    print(
        f"[DTI_FETCH_DONE] Ligand phys={desc2d.shape}+{desc3d.shape} (3D={100*np.mean(valid_3d):.2f}%), "
        f"fp={fp_all.shape} | Total={(time.time()-t0)/60:.2f}m",
        flush=True,
    )


if __name__ == "__main__":
    main()
