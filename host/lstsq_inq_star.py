#!/usr/bin/env python3
"""lstsq in_q* from Strata visit5 q(+sink) vs FS inq/cur (memmap pack, no full load).

Expects:
  /tmp/strata_v5_minctx{N}/  from host/strata_dump_visit5_minctx.sh
  /tmp/fs_L5_p{qp}_{inq,cur,q,sink}.f32 from ablate dumps
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = str(ROOT / "nvdimm/sq15-aligned.strata")
BASE = 4096
H, QD, NH, HD = 2304, 3072, 24, 128
MINCTX = {0: 1, 1: 2, 2: 3, 4: 5, 8: 9}


def tens(man: dict, name: str) -> dict:
    for t in man["trunk_tensors"]:
        if t["name"] == name:
            return t
    raise KeyError(name)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size != b.size or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else float("nan")


def load_bf16(man: dict, name: str, rows: int, cols: int) -> np.ndarray:
    t = tens(man, name)
    raw = np.fromfile(
        PACK, dtype="<u2", count=rows * cols, offset=BASE + t["offset"]
    ).reshape(rows, cols)
    return (raw.astype(np.uint32) << 16).view(np.float32)


def load_f32(man: dict, name: str, rows: int, cols: int) -> np.ndarray:
    t = tens(man, name)
    return np.fromfile(
        PACK, dtype="<f4", count=rows * cols, offset=BASE + t["offset"]
    ).reshape(rows, cols)


def main() -> int:
    man = json.loads((ROOT / "fixtures/sq15_sections/manifest.json").read_text())
    Wq = load_bf16(man, "model.llm.layers.5.attn.wq_du.weight", QD, H)
    Ws = load_f32(man, "model.llm.layers.5.attn.attn_sink_proj.weight", NH, H)
    print(
        f"{'qp':>3} {'q↔ST':>7} {'sink↔ST':>8} {'inq↔*':>8} {'cur↔*':>8} "
        f"{'q←*':>7} {'s←*':>7}"
    )
    w_sink = 80.0
    for qp, mc in MINCTX.items():
        st = Path(f"/tmp/strata_v5_minctx{mc}")
        if not st.exists():
            continue
        Sq = np.fromfile(st / "q.f32", dtype=np.float32)
        Ss = np.fromfile(st / "sink.f32", dtype=np.float32)
        finq = np.fromfile(f"/tmp/fs_L5_p{qp}_inq.f32", dtype=np.float32)
        fcur = np.fromfile(f"/tmp/fs_L5_p{qp}_cur.f32", dtype=np.float32)
        fq = np.fromfile(f"/tmp/fs_L5_p{qp}_q.f32", dtype=np.float32)
        fs = np.fromfile(f"/tmp/fs_L5_p{qp}_sink.f32", dtype=np.float32)
        A = np.vstack([Wq.astype(np.float64), w_sink * Ws.astype(np.float64)])
        b = np.concatenate([Sq.astype(np.float64), w_sink * Ss.astype(np.float64)])
        star, *_ = np.linalg.lstsq(A, b, rcond=None)
        star = star.astype(np.float32)
        print(
            f"{qp:3d} {corr(fq, Sq):7.4f} {corr(fs, Ss):8.4f} "
            f"{corr(finq, star):8.4f} {corr(fcur, star):8.4f} "
            f"{corr(Wq @ star, Sq):7.4f} {corr(Ws @ star, Ss):7.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
