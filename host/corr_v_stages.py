#!/usr/bin/env python3
"""Corr V_pre / V_mid / V_rms (FS) vs Strata V[-1] for mapped visits.

WARNING: Strata V/K dumps are POST kv_sconv_dynamic + POST value_rms.
V_pre↔ST_V is an apples-to-oranges ceiling (~0.69 even when V_pre is fine).
Prefer V_rms/K (post) columns, or host/corr_l5_kv_series.py for pos curves.

Expects dumps from:
  INK_SKIP_MOE=1 INK_DUMP_ATTN_TENSORS=134 INK_DUMP_ATTN_ALL=1 ./build/ablate_host --n=135 ...
moved into FS_DIR (default /tmp/fs_vstage), and Strata raw dirs under /tmp/strata_visits + v5.
"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import numpy as np
except ImportError as e:  # pragma: no cover
    raise SystemExit("numpy required") from e

SEQ = [
    (5, 5, 0, Path("/tmp/strata_attn_v5")),
    (11, 11, 0, Path("/tmp/strata_visits/v11")),
    (17, 17, 0, Path("/tmp/strata_visits/v17")),
    (41, 17, 2, Path("/tmp/strata_visits/v41")),
    (47, 23, 0, Path("/tmp/strata_visits/v47")),
]


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size != b.size or a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs-dir", type=Path, default=Path("/tmp/fs_vstage"))
    args = ap.parse_args()
    print(f"{'slot':<14} {'V_pre':>7} {'V_mid':>7} {'V_rms':>7} {'K':>7} {'Y':>7}")
    for v, L, p, st in SEQ:
        def ld(suf: str):
            path = args.fs_dir / f"fs_attn_L{L:02d}_p{p}_{suf}.f32"
            return np.fromfile(path, dtype=np.float32) if path.exists() else None

        vp, vm, vr, fk, fy = ld("v_pre"), ld("v_mids"), ld("v"), ld("k"), ld("y")
        if not st.exists() or vr is None:
            print(f"v{v:02d} missing")
            continue
        SV = np.fromfile(st / "V.f32", dtype=np.float32).reshape(-1, 1024)[-1]
        SK = np.fromfile(st / "K.f32", dtype=np.float32).reshape(-1, 1024)[-1]
        sy = np.fromfile(st / "attn_out.f32", dtype=np.float32)
        print(
            f"v{v:02d}↔L{L}p{p}   "
            f"{corr(vp, SV) if vp is not None else float('nan'):7.3f} "
            f"{corr(vm, SV) if vm is not None else float('nan'):7.3f} "
            f"{corr(vr, SV):7.3f} "
            f"{corr(fk, SK) if fk is not None else float('nan'):7.3f} "
            f"{corr(fy, sy) if fy is not None else float('nan'):7.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
