"""Extract 100% Commercial-Permissive Dual-Modality Foundation Representations for BW-DTI-PRISM:
  1) Quadruple Permissive Chemical Language Models (2,688-d, MIT / Apache-2.0):
       - DeepChem/ChemBERTa-77M-MTR (768-d, MIT)
       - DeepChem/ChemBERTa-77M-MLM (384-d, MIT)
       - seyonec/ChemBERTa-zinc-base-v1 (768-d, MIT)
       - ibm/MoLFormer-XL-both-10pct (768-d, Apache-2.0)
  2) Multi-Scale Permissive Protein Language Models (Meta AI ESM-2, MIT):
       - facebook/esm2_t12_35M_UR50D (480-d mean + 480-d std = 960-d, MIT)
       - facebook/esm2_t30_150M_UR50D (640-d mean, MIT)
     Total Protein LM = 1,600-d (long targets > 1022 AA use head+tail 511+511 AA window mean pooling).

Strictly molecule-intrinsic & sequence-intrinsic (ZERO label or split information accessed!).
"""
from __future__ import annotations

import gc
import os
import time
import warnings
from pathlib import Path
from typing import List

os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def encode_smiles(model_id: str, smiles: List[str], batch_size: int = 32, max_len: int = 256, trust: bool = False, use_fp16: bool = True) -> np.ndarray:
    t0 = time.time()
    dev = DEVICE
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust)
    try:
        mod = AutoModel.from_pretrained(model_id, trust_remote_code=trust).to(dev).eval()
        if use_fp16 and dev.type == "cuda":
            mod = mod.half()
        # Probe 1 mini-batch for VRAM headroom
        enc0 = tok(smiles[:4], padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        _ = mod(**enc0)
        del enc0
    except RuntimeError:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        dev = torch.device("cpu")
        mod = AutoModel.from_pretrained(model_id, trust_remote_code=trust).to(dev).eval()
        batch_size = 64
        print(f"  [ChemLM] {model_id}: VRAM tight, cleanly running on CPU", flush=True)
    chunks = []
    for i in range(0, len(smiles), batch_size):
        b = smiles[i : i + batch_size]
        enc = tok(b, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(dev)
        out = mod(**enc)
        h = out.last_hidden_state.float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        chunks.append(pooled.cpu().numpy().astype(np.float16))
    arr = np.vstack(chunks)
    del mod, tok
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [ChemLM] {model_id:35s} -> {arr.shape} ({time.time()-t0:.1f}s, {dev})", flush=True)
    return arr


@torch.no_grad()
def encode_proteins_esm2(model_id: str, seqs: List[str], include_std: bool = False, max_len: int = 1022, batch_size: int = 2) -> np.ndarray:
    """Encode unique protein sequences via Meta AI ESM-2 (MIT). For sequences > 1022 AA,
    encodes both N-terminal (first 511 AA) and C-terminal (last 511 AA) concatenated to 1022 AA
    so catalytic kinase/binding domains near either terminus are preserved!
    """
    t0 = time.time()
    dev = DEVICE
    tok = AutoTokenizer.from_pretrained(model_id)
    try:
        mod = AutoModel.from_pretrained(model_id).to(dev).eval()
        if dev.type == "cuda":
            mod = mod.half()
        enc0 = tok([seqs[0][:256]], padding=True, truncation=True, max_length=258, return_tensors="pt").to(dev)
        _ = mod(**enc0)
        del enc0
    except RuntimeError:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        dev = torch.device("cpu")
        mod = AutoModel.from_pretrained(model_id).to(dev).eval()
        batch_size = 4
        print(f"  [ProtLM] {model_id}: VRAM tight, cleanly running on CPU", flush=True)

    # Sort by length for minimal padding waste, then unsort back to original index order
    proc = [s if len(s) <= max_len else (s[: max_len // 2] + s[-(max_len // 2) :]) for s in seqs]
    order = sorted(range(len(proc)), key=lambda i: len(proc[i]))
    dim = int(mod.config.hidden_size)
    out_dim = dim * 2 if include_std else dim
    res = np.zeros((len(seqs), out_dim), dtype=np.float16)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        b = [proc[i] for i in idxs]
        try:
            enc = tok(b, padding=True, truncation=True, max_length=max_len + 2, return_tensors="pt").to(dev)
            out = mod(**enc)
        except RuntimeError:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            dev = torch.device("cpu")
            mod = mod.float().to(dev)
            enc = tok(b, padding=True, truncation=True, max_length=max_len + 2, return_tensors="pt").to(dev)
            out = mod(**enc)
            print(f"  [ProtLM] {model_id}: switched to CPU at {start}/{len(seqs)} due to long seq VRAM", flush=True)
        h = out.last_hidden_state.float()  # (B, L, D)
        # Exclude BOS (pos 0) and EOS/PAD tokens using attention mask
        mask = enc["attention_mask"].clone().float()
        mask[:, 0] = 0.0
        lengths = enc["attention_mask"].sum(dim=1)
        for bi in range(len(idxs)):
            eos_pos = int(lengths[bi].item()) - 1
            if eos_pos > 0:
                mask[bi, eos_pos] = 0.0
        m3 = mask.unsqueeze(-1)
        denom = m3.sum(dim=1).clamp(min=1.0)
        mean_v = (h * m3).sum(dim=1) / denom
        if include_std:
            var_v = ((h - mean_v.unsqueeze(1)).pow(2) * m3).sum(dim=1) / denom
            std_v = torch.sqrt(var_v.clamp(min=1e-6))
            vec = torch.cat([mean_v, std_v], dim=-1)
        else:
            vec = mean_v
        res[idxs] = vec.cpu().numpy().astype(np.float16)
        if (start // batch_size + 1) % 60 == 0:
            print(f"    [ESM-2] {model_id}: {start+len(idxs)}/{len(seqs)} ({time.time()-t0:.1f}s)", flush=True)

    del mod, tok
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  [ProtLM] {model_id:35s} -> {res.shape} ({time.time()-t0:.1f}s)", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    smiles = [l.strip() for l in (CACHE_DIR / "unique_smiles.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    targets = [l.strip() for l in (CACHE_DIR / "unique_targets.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"[DTI_LM] Encoding {len(smiles)} SMILES & {len(targets)} targets on {DEVICE}", flush=True)

    chem_path = CACHE_DIR / "dti_chem_lm.npz"
    if not chem_path.exists():
        emb_mtr = encode_smiles("DeepChem/ChemBERTa-77M-MTR", smiles, batch_size=32)
        emb_mlm = encode_smiles("DeepChem/ChemBERTa-77M-MLM", smiles, batch_size=32)
        emb_zinc = encode_smiles("seyonec/ChemBERTa-zinc-base-v1", smiles, batch_size=32)
        emb_molf = encode_smiles("ibm/MoLFormer-XL-both-10pct", smiles, batch_size=32, trust=True, use_fp16=False)
        np.savez_compressed(chem_path, emb_mtr=emb_mtr, emb_mlm=emb_mlm, emb_zinc=emb_zinc, emb_molformer=emb_molf)
        print(f"[DTI_LM] Saved {chem_path} ({chem_path.stat().st_size:,} B)", flush=True)

    prot_path = CACHE_DIR / "dti_prot_lm.npz"
    if not prot_path.exists():
        emb_esm35 = encode_proteins_esm2("facebook/esm2_t12_35M_UR50D", targets, include_std=True, batch_size=2)
        emb_esm150 = encode_proteins_esm2("facebook/esm2_t30_150M_UR50D", targets, include_std=False, batch_size=2)
        np.savez_compressed(prot_path, emb_esm35=emb_esm35, emb_esm150=emb_esm150)
        print(f"[DTI_LM] Saved {prot_path} ({prot_path.stat().st_size:,} B)", flush=True)

    print(f"[DTI_LM_DONE] Elapsed={(time.time()-t0)/60:.2f}m", flush=True)


if __name__ == "__main__":
    main()
