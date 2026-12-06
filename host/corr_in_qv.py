#!/usr/bin/env python3
"""Corr FS in_q/in_v/q/V_pre vs Strata dumps (and in_q↔in_v structure).

Expects INK_DUMP_ATTN_ALL dumps with *_inq/_ink/_inv/_v_pre/_q/_sink.f32
under --fs-dir, and Strata raw dirs (default /tmp/strata_visits + v5).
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


def last_row(path: Path, width: int) -> np.ndarray:
    x = np.fromfile(path, dtype=np.float32)
    if x.size % width == 0 and x.size >= width:
        return x.reshape(-1, width)[-1]
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fs-dir", type=Path, default=Path("/tmp/fs135"))
    args = ap.parse_args()
    print(
        f"{'slot':<12} {'q':>6} {'sink':>6} {'Vpre':>6} "
        f"{'qin↔vin':>8} {'qin↔kin':>8}"
    )
    for vis, L, p, st in SEQ:
        def ld(suf: str) -> np.ndarray:
            return np.fromfile(
                args.fs_dir / f"fs_attn_L{L:02d}_p{p}_{suf}.f32",
                dtype=np.float32,
            )

        fq, fsink, vpre = ld("q"), ld("sink"), ld("v_pre")
        inq, ink, inv = ld("inq"), ld("ink"), ld("inv")
        sq = np.fromfile(st / "q.f32", dtype=np.float32)
        ss = np.fromfile(st / "sink.f32", dtype=np.float32)
        SV = last_row(st / "V.f32", 1024)
        print(
            f"v{vis:02d} L{L}p{p:<2} {corr(fq, sq):6.3f} {corr(fsink, ss):6.3f} "
            f"{corr(vpre, SV):6.3f} {corr(inq, inv):8.3f} {corr(inq, ink):8.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
