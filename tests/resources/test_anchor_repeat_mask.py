"""anchors/repeat_mask.py: N-masking of dispersed repeats in anchors."""
from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import yaml

from hlaont.resources.anchors import repeat_mask

ANCHORS_DIR = Path(repeat_mask.__file__).parent


def _library_seq() -> str:
    with gzip.open(repeat_mask.REPEAT_LIBRARY, "rt") as fh:
        return "".join(l.strip() for l in fh if not l.startswith(">"))


def test_repeat_copy_inside_anchor_is_masked_with_padding():
    rng = random.Random(1)
    flank = lambda n: "".join(rng.choice("ACGT") for _ in range(n))
    rep = _library_seq()[500:1500]
    left, right = flank(2000), flank(2000)
    anchor = left + rep + right
    ivs = repeat_mask.mask_intervals({"X*1": anchor, "Y*1": flank(4000)})
    assert "Y*1" not in ivs
    (s, e), = ivs["X*1"]
    assert abs(s - (len(left) - repeat_mask.PAD_BP)) <= 10
    assert abs(e - (len(left) + len(rep) + repeat_mask.PAD_BP)) <= 10
    masked = repeat_mask.apply_mask(anchor, ivs["X*1"])
    assert len(masked) == len(anchor) and masked[:s] == anchor[:s] and set(masked[s:e]) == {"N"}


def test_shipped_anchors_match_genes_yaml_mask_flags():
    genes = yaml.safe_load((ANCHORS_DIR.parent / "genes.yaml").read_text())["genes"]
    flagged = sorted(g["gene"] for g in genes if g.get("anchor_repeat_mask"))
    manifest = json.loads((ANCHORS_DIR / "anchors_manifest.json").read_text())
    assert manifest["repeat_masked"]["genes"] == flagged
    seqs: dict[str, list[str]] = {}
    name = None
    with gzip.open(ANCHORS_DIR / "anchors.fa.gz", "rt") as fh:
        for line in fh:
            if line.startswith(">"):
                name = line[1:].split()[0]; seqs[name] = []
            else:
                seqs[name].append(line.strip())
    for allele, s in seqs.items():
        has_n = "N" in "".join(s)
        assert has_n == (allele in manifest["repeat_masked"]["intervals"]), allele
        assert has_n == (allele.split("*")[0] in flagged), allele
