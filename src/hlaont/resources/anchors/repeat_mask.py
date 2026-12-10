"""Hard-mask dispersed repeats in anchors (run by build.py / update-anchors).

Genes with `anchor_repeat_mask: true` in genes.yaml have their anchors
aligned (minimap2 asm20) against repeat_mask.fa.gz; every alignment of at
least MIN_HIT_BP is replaced with N, padded by PAD_BP on both sides. Length
is preserved, so anchors.meta.tsv.gz lengths and Stage 0 coverage maths are
unchanged; cn.stage0_depth_by_gene excludes the N bases from its depth
denominator.

Why: HLA-DRB9's assembly-derived anchors carry a 3.1 kb L1PA5 element with
~16 copies across the MHC. Before masking, reads from those copies passed
the sieve (2.6 kb hit = 19% of a 13.7 kb anchor), and DRB9 came out at
CN ~11 in every sample tested (HG00097, HG03583, HG00171, H1437).
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
REPEAT_LIBRARY = HERE / "repeat_mask.fa.gz"

MIN_HIT_BP = 300
PAD_BP = 50


def mask_intervals(
    seqs: dict[str, str],
    library: Path = REPEAT_LIBRARY,
    *,
    minimap2_bin: str = "minimap2",
    min_hit_bp: int = MIN_HIT_BP,
    pad_bp: int = PAD_BP,
) -> dict[str, list[tuple[int, int]]]:
    """name -> merged, padded [start, end) intervals hit by the repeat library."""
    if not seqs:
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        query = Path(tmp) / "anchors.fa"
        query.write_text("".join(f">{n}\n{s}\n" for n, s in seqs.items()))
        proc = subprocess.run(
            [minimap2_bin, "-c", "-x", "asm20", "-N", "50", "-p", "0.05",
             str(library), str(query)],
            capture_output=True, text=True, check=True,
        )
    raw: dict[str, list[tuple[int, int]]] = {}
    for line in proc.stdout.splitlines():
        f = line.split("\t")
        name, qlen, qs, qe = f[0], int(f[1]), int(f[2]), int(f[3])
        if qe - qs < min_hit_bp:
            continue
        raw.setdefault(name, []).append((max(0, qs - pad_bp), min(qlen, qe + pad_bp)))
    merged: dict[str, list[tuple[int, int]]] = {}
    for name, ivs in raw.items():
        out: list[tuple[int, int]] = []
        for s, e in sorted(ivs):
            if out and s <= out[-1][1]:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        merged[name] = out
    return merged


def apply_mask(seq: str, intervals: list[tuple[int, int]]) -> str:
    chars = list(seq)
    for s, e in intervals:
        chars[s:e] = "N" * (e - s)
    return "".join(chars)
