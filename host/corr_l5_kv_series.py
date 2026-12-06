#!/usr/bin/env python3
"""Corr L5p0 FS K/V series vs strata_attn_v5 row-wise.

Post files (required): /tmp/fs_l5_series_{k,v}.f32
Optional pre:          /tmp/fs_l5_series_{k,v}_pre.f32

Strata K/V are POST-sconv + POST-rms/clip — prefer post columns.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

KV = 1024
HD = 128
NH = 8


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size != b.size or float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def load_series(path: Path, n_hint: int | None = None) -> np.ndarray | None:
    if not path.exists():
        return None
    x = np.fromfile(path, dtype=np.float32)
    n = x.size // KV
    if x.size != n * KV:
        raise SystemExit(f"bad shape {path}: {x.size}")
    if n_hint is not None and n != n_hint:
        raise SystemExit(f"{path}: n={n} != {n_hint}")
    return x.reshape(n, KV)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--st-dir", type=Path, default=Path("/tmp/strata_attn_v5"))
    ap.add_argument("--pos", default="0,1,2,3,4,8,16,31")
    ap.add_argument("--heads", action="store_true", help="per-head corr at listed pos")
    args = ap.parse_args()
    fk = load_series(Path("/tmp/fs_l5_series_k.f32"))
    fv = load_series(Path("/tmp/fs_l5_series_v.f32"))
    if fk is None or fv is None:
        raise SystemExit("missing /tmp/fs_l5_series_{k,v}.f32")
    n = fk.shape[0]
    fkp = load_series(Path("/tmp/fs_l5_series_k_pre.f32"), n)
    fvp = load_series(Path("/tmp/fs_l5_series_v_pre.f32"), n)
    sk = np.fromfile(args.st_dir / "K.f32", dtype=np.float32).reshape(-1, KV)
    sv = np.fromfile(args.st_dir / "V.f32", dtype=np.float32).reshape(-1, KV)
    if args.pos.strip() == "all":
        positions = list(range(min(n, sk.shape[0])))
    else:
        positions = [int(x) for x in args.pos.split(",") if x.strip()]
    print(f"FS n={n}  ST n={sk.shape[0]}  (ST = post-sconv/post-rms)")
    hdr = f"{'pos':>4} {'K':>8} {'V':>8}"
    if fkp is not None:
        hdr += f" {'K_pre':>8} {'V_pre':>8}"
    print(hdr)
    for p in positions:
        if p < 0 or p >= n or p >= sk.shape[0]:
            print(f"{p:>4} n/a")
            continue
        line = f"{p:>4} {corr(fk[p], sk[p]):8.4f} {corr(fv[p], sv[p]):8.4f}"
        if fkp is not None and fvp is not None:
            line += f" {corr(fkp[p], sk[p]):8.4f} {corr(fvp[p], sv[p]):8.4f}"
        print(line)
        if args.heads:
            for h in range(NH):
                sl = slice(h * HD, (h + 1) * HD)
                print(
                    f"     h{h} K={corr(fk[p, sl], sk[p, sl]):.4f} "
                    f"V={corr(fv[p, sl], sv[p, sl]):.4f}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
