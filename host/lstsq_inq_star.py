#!/usr/bin/env python3
"""lstsq in_q* from Strata visit5 q(+sink,+rel) vs FS inq/cur (memmap pack).

Fixes the q_l2_clip.scale bias: Strata q.f32 is POST q_l2_clip (per-dim scale
times Wq @ in_q, then per-head L2 clip at 22.627417). Solving raw Wq @ x = Sq
without q_l2_clip.scale and without masking clipped heads biases star heavily.

Expects:
  /tmp/strata_v5_minctx{N}/              from host/strata_dump_visit5_minctx.sh
  /tmp/fs_L5_p{qp}_{inq,cur,q,sink}.f32  from ablate dumps (or prelude dumps)
  /tmp/fs_prelude_p{qp}_{embed,attn0..4,moe0..4,curL5,inqL5}.f32 (optional)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACK = str(ROOT / "nvdimm/sq15-aligned.strata")
BASE = 4096
H, QD, NH, HD, D_REL = 2304, 3072, 24, 128, 16
QK_CLIP = 22.627417
REL_CLIP = 8.0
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


def load_f32(man: dict, name: str, shape: tuple[int, ...]) -> np.ndarray:
    t = tens(man, name)
    count = int(np.prod(shape))
    return np.fromfile(
        PACK, dtype="<f4", count=count, offset=BASE + t["offset"]
    ).reshape(shape)


def apply_scale_l2_clip(
    vec: np.ndarray, scale: np.ndarray | None, n_head: int, head_dim: int, thresh: float
) -> np.ndarray:
    out = np.asarray(vec, np.float64).reshape(n_head, head_dim).copy()
    if scale is not None:
        out *= np.asarray(scale, np.float64).reshape(n_head, head_dim)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    factors = np.where(norms > thresh, thresh / (norms + 1e-6), 1.0)
    return (out * factors).ravel()


def solve_inq_star(
    Wq: np.ndarray,
    Ws: np.ndarray,
    q_scale: np.ndarray | None,
    Sq: np.ndarray,
    Ss: np.ndarray,
    *,
    raw_wq: bool = False,
    w_sink: float = 80.0,
    Wr: np.ndarray | None = None,
    r_scale: np.ndarray | None = None,
    Sr: np.ndarray | None = None,
    w_rel: float = 1.0,
    clip_tol: float = 22.55,
    rel_clip_tol: float = 7.95,
) -> tuple[np.ndarray, int, int]:
    """Solve for in_q* using unclipped scaled Q rows (+ sink + optional rel).

    Returns (star[H], n_unclipped_q_heads, n_unclipped_r_heads).
    """
    Sq_h = np.asarray(Sq, np.float64).reshape(NH, HD)
    if raw_wq:
        Wq_eff = Wq.astype(np.float64)
        q_mask = np.ones(NH, dtype=bool)
    else:
        assert q_scale is not None
        Wq_eff = Wq.astype(np.float64) * q_scale.astype(np.float64).reshape(QD, 1)
        q_norms = np.linalg.norm(Sq_h, axis=1)
        q_mask = q_norms < clip_tol
        if not np.any(q_mask):
            q_mask = np.ones(NH, dtype=bool)

    row_mask = np.repeat(q_mask, HD)
    blocks_A = [Wq_eff[row_mask], w_sink * Ws.astype(np.float64)]
    blocks_b = [Sq.astype(np.float64)[row_mask], w_sink * Ss.astype(np.float64)]

    n_r_kept = 0
    if Wr is not None and r_scale is not None and Sr is not None and not raw_wq:
        Sr_h = np.asarray(Sr, np.float64).reshape(NH, D_REL)
        r_norms = np.linalg.norm(Sr_h, axis=1)
        r_mask = r_norms < rel_clip_tol
        n_r_kept = int(r_mask.sum())
        if n_r_kept > 0:
            Wr_eff = (
                Wr.astype(np.float64)
                * r_scale.astype(np.float64).reshape(NH * D_REL, 1)
            )
            r_row_mask = np.repeat(r_mask, D_REL)
            blocks_A.append(w_rel * Wr_eff[r_row_mask])
            blocks_b.append(w_rel * Sr.astype(np.float64)[r_row_mask])

    A = np.vstack(blocks_A)
    b = np.concatenate(blocks_b)
    star, *_ = np.linalg.lstsq(A, b, rcond=None)
    return star.astype(np.float32), int(q_mask.sum()), n_r_kept


def decompose_prelude(qp: int, star: np.ndarray, q_norm: np.ndarray) -> None:
    names = ["embed"] + [
        f"{kind}{L}" for L in range(5) for kind in ("attn", "moe")
    ]
    vecs = []
    present = []
    for nm in names:
        p = Path(f"/tmp/fs_prelude_p{qp}_{nm}.f32")
        if p.exists():
            v = np.fromfile(p, dtype=np.float32)
            if v.size == H and float(np.linalg.norm(v)) > 1e-12:
                vecs.append(v.astype(np.float64))
                present.append(nm)
    if not vecs:
        return
    # Invert q_input_norm.weight (up to global RMS scalar).
    qn = np.asarray(q_norm, np.float64).ravel()
    safe_qn = np.where(np.abs(qn) > 1e-6, qn, 1.0)
    mix_star = star.astype(np.float64) / safe_qn
    B = np.column_stack(vecs)  # [H, K]
    coef, *_ = np.linalg.lstsq(B, mix_star, rcond=None)
    recon = B @ coef

    cur_p = Path(f"/tmp/fs_prelude_p{qp}_curL5.f32")
    cur_c = float("nan")
    if cur_p.exists():
        cur = np.fromfile(cur_p, dtype=np.float32)
        cur_c = corr(cur, mix_star)

    print(
        f"   prelude decomp qp={qp}: curL5↔mix*={cur_c:.4f}  "
        f"span({len(present)})↔mix*={corr(recon, mix_star):.4f}"
    )
    parts = [f"{nm}={c:+.3f}" for nm, c in zip(present, coef)]
    print("     coefs:", "  ".join(parts))


def load_fs_pair(qp: int) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    inq_p = Path(f"/tmp/fs_L5_p{qp}_inq.f32")
    if not inq_p.exists():
        inq_p = Path(f"/tmp/fs_prelude_p{qp}_inqL5.f32")
    cur_p = Path(f"/tmp/fs_L5_p{qp}_cur.f32")
    if not cur_p.exists():
        cur_p = Path(f"/tmp/fs_prelude_p{qp}_curL5.f32")
    q_p = Path(f"/tmp/fs_L5_p{qp}_q.f32")
    s_p = Path(f"/tmp/fs_L5_p{qp}_sink.f32")
    finq = np.fromfile(inq_p, dtype=np.float32) if inq_p.exists() else None
    fcur = np.fromfile(cur_p, dtype=np.float32) if cur_p.exists() else None
    fq = np.fromfile(q_p, dtype=np.float32) if q_p.exists() else None
    fs = np.fromfile(s_p, dtype=np.float32) if s_p.exists() else None
    return finq, fcur, fq, fs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-wq", action="store_true", help="reproduce legacy unscaled Wq solve")
    ap.add_argument("--with-rel", action="store_true", help="include wr_du * rel_l2_clip.scale if rel.f32 exists")
    ap.add_argument("--decompose-prelude", action="store_true", help="regress mix*=star/q_norm onto L0..4 sublayers")
    ap.add_argument("--w-sink", type=float, default=80.0)
    args = ap.parse_args()

    man = json.loads((ROOT / "fixtures/sq15_sections/manifest.json").read_text())
    Wq = load_bf16(man, "model.llm.layers.5.attn.wq_du.weight", QD, H)
    Ws = load_f32(man, "model.llm.layers.5.attn.attn_sink_proj.weight", (NH, H))
    q_scale = load_f32(man, "model.llm.layers.5.attn.q_l2_clip.scale", (NH, HD))
    q_norm = load_f32(man, "model.llm.layers.5.q_input_norm.weight", (H,))

    Wr = r_scale = None
    if args.with_rel:
        Wr = load_bf16(man, "model.llm.layers.5.attn.wr_du.weight", NH * D_REL, H)
        r_scale = load_f32(man, "model.llm.layers.5.attn.rel_l2_clip.scale", (NH, D_REL))

    mode = "RAW_WQ (biased)" if args.raw_wq else ("SCALED_CLIP+REL" if args.with_rel else "SCALED_CLIP")
    print(f"# mode={mode}  w_sink={args.w_sink}")
    print(
        f"{'qp':>3} {'q↔ST':>7} {'sink↔ST':>8} {'inq↔*':>8} {'cur↔*':>8} "
        f"{'q←*':>7} {'s←*':>7} {'keepQ':>6}"
    )
    for qp, mc in MINCTX.items():
        st = Path(f"/tmp/strata_v5_minctx{mc}")
        if not st.exists():
            continue
        Sq = np.fromfile(st / "q.f32", dtype=np.float32)
        Ss = np.fromfile(st / "sink.f32", dtype=np.float32)
        Sr = None
        if args.with_rel and (st / "rel.f32").exists():
            Sr = np.fromfile(st / "rel.f32", dtype=np.float32)
            if Sr.size != NH * D_REL:
                Sr = None

        finq, fcur, fq, fs = load_fs_pair(qp)
        if finq is None:
            continue

        star, kept_q, _ = solve_inq_star(
            Wq,
            Ws,
            q_scale,
            Sq,
            Ss,
            raw_wq=args.raw_wq,
            w_sink=args.w_sink,
            Wr=Wr,
            r_scale=r_scale,
            Sr=Sr,
        )
        q_from_star = (
            (Wq @ star)
            if args.raw_wq
            else apply_scale_l2_clip(Wq @ star, q_scale, NH, HD, QK_CLIP)
        )
        q_st_c = corr(fq, Sq) if fq is not None else float("nan")
        s_st_c = corr(fs, Ss) if fs is not None else float("nan")
        cur_c = corr(fcur, star) if fcur is not None else float("nan")
        print(
            f"{qp:3d} {q_st_c:7.4f} {s_st_c:8.4f} "
            f"{corr(finq, star):8.4f} {cur_c:8.4f} "
            f"{corr(q_from_star, Sq):7.4f} {corr(Ws @ star, Ss):7.4f} "
            f"{kept_q:2d}/24"
        )
        if args.decompose_prelude:
            decompose_prelude(qp, star, q_norm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
