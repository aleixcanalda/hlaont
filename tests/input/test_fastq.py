"""Unit tests for the Stage 0 FASTQ anchor sieve (DESIGN.md S3.2)."""
from __future__ import annotations

import gzip
import random
from pathlib import Path

from hlaont.input.fastq import SieveParams, SieveStats, sieve_fastq

# Small, well-separated synthetic anchor set: one target gene, one decoy
# gene, deliberately different sequences (not real HLA data -- the sieve's
# logic is what's under test, not minimap2's ability to align real alleles).
_RNG = random.Random(0)


def _random_seq(n: int) -> str:
    return "".join(_RNG.choice("ACGT") for _ in range(n))


TARGET_SEQ = _random_seq(1000)
DECOY_SEQ = _random_seq(1000)


def _write_anchors(tmp_path: Path) -> tuple[Path, Path]:
    fasta = tmp_path / "anchors.fa.gz"
    with gzip.open(fasta, "wt") as fh:
        fh.write(f">TESTGENE-A*01:01\n{TARGET_SEQ}\n")
        fh.write(f">TESTGENE-B*01:01\n{DECOY_SEQ}\n")

    meta = tmp_path / "anchors.meta.tsv.gz"
    with gzip.open(meta, "wt") as fh:
        fh.write("gene\tallele\trole\tsource\tcluster_size\tlength\n")
        fh.write(f"TESTGENE-A\tTESTGENE-A*01:01\ttarget\ttest\t1\t{len(TARGET_SEQ)}\n")
        fh.write(f"TESTGENE-B\tTESTGENE-B*01:01\tdecoy\ttest\t1\t{len(DECOY_SEQ)}\n")

    return fasta, meta


def _write_fastq(tmp_path: Path, reads: dict[str, str]) -> Path:
    fq = tmp_path / "reads.fq"
    with open(fq, "w") as fh:
        for read_id, seq in reads.items():
            fh.write(f"@{read_id}\n{seq}\n+\n{'I' * len(seq)}\n")
    return fq


def _params(tmp_path: Path, **overrides) -> SieveParams:
    d = dict(min_anchor_coverage=0.4, anchor_edge_distance_bp=200, mismatch_rate_multiplier=10.0)
    d.update(overrides)
    return SieveParams(**d)


def test_read_covering_target_is_kept(tmp_path):
    fasta, meta = _write_anchors(tmp_path)
    # 60% of the target anchor, well clear of both ends -- clears the 40%
    # coverage bar outright, no edge rescue needed.
    read_seq = TARGET_SEQ[200:800]
    fq = _write_fastq(tmp_path, {"r1": read_seq})

    stats = SieveStats()
    reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                              params=_params(tmp_path), stats=stats))

    assert len(reads) == 1
    assert reads[0].read_id == "r1"
    assert reads[0].hits[0].gene == "TESTGENE-A"
    assert reads[0].hits[0].mismatch_rate == 0.0
    assert stats.n_kept == 1
    assert stats.kept_per_gene == {"TESTGENE-A": 1}


def test_low_coverage_not_near_edge_is_dropped(tmp_path):
    fasta, meta = _write_anchors(tmp_path)
    # Only 20% coverage, and the aligned region sits well inside the anchor
    # (not within 200bp of either end) -- fails both the coverage bar and
    # the edge-rescue clause.
    read_seq = TARGET_SEQ[400:600]
    fq = _write_fastq(tmp_path, {"r1": read_seq})

    stats = SieveStats()
    reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                              params=_params(tmp_path), stats=stats))

    assert reads == []
    assert stats.n_dropped_no_qualifying_alignment == 1
    assert stats.n_kept == 0


def test_low_coverage_near_edge_is_rescued(tmp_path):
    fasta, meta = _write_anchors(tmp_path)
    # Covers 38% of the anchor but starts at 0 (edge rescue). Must be
    # >= ~350bp: -s350 hides shorter matches.
    read_seq = TARGET_SEQ[0:380]
    fq = _write_fastq(tmp_path, {"r1": read_seq})

    stats = SieveStats()
    reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                              params=_params(tmp_path), stats=stats))

    assert len(reads) == 1
    assert reads[0].hits[0].gene == "TESTGENE-A"


def test_read_matching_only_decoy_is_dropped_entirely(tmp_path):
    fasta, meta = _write_anchors(tmp_path)
    read_seq = DECOY_SEQ[200:800]
    fq = _write_fastq(tmp_path, {"r1": read_seq})

    stats = SieveStats()
    reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                              params=_params(tmp_path), stats=stats))

    assert reads == []
    assert stats.n_dropped_decoy_or_score_filter == 1
    assert stats.n_kept == 0
    assert stats.kept_per_gene == {}


def test_stats_accumulate_across_mixed_reads(tmp_path):
    fasta, meta = _write_anchors(tmp_path)
    fq = _write_fastq(tmp_path, {
        "keep1": TARGET_SEQ[200:800],
        "keep2": TARGET_SEQ[100:900],
        "drop_decoy": DECOY_SEQ[200:800],
        "drop_no_hit": "A" * 50,
    })

    stats = SieveStats()
    reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                              params=_params(tmp_path), stats=stats))

    assert {r.read_id for r in reads} == {"keep1", "keep2"}
    assert stats.n_reads == 4
    assert stats.n_kept == 2
    assert stats.n_dropped_decoy_or_score_filter == 1
    assert stats.n_dropped_no_qualifying_alignment == 1
    assert stats.kept_per_gene == {"TESTGENE-A": 2}


def test_sieve_is_deterministic_across_reruns(tmp_path):
    fasta, meta = _write_anchors(tmp_path)
    fq = _write_fastq(tmp_path, {
        "r1": TARGET_SEQ[200:800],
        "r2": DECOY_SEQ[200:800],
        "r3": TARGET_SEQ[0:150],
    })

    def run():
        stats = SieveStats()
        reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                                  params=_params(tmp_path), stats=stats))
        return [(r.read_id, r.hits) for r in reads], stats

    result_a, stats_a = run()
    result_b, stats_b = run()

    assert result_a == result_b
    assert stats_a == stats_b


def test_default_params_load_from_resources_models():
    params = SieveParams.load()
    # 0.4 -> 0.1, 2026-08-31/09-01 session -- see stage0_fastq_sieve.yaml's
    # own comment for the real-data rationale.
    assert params.min_anchor_coverage == 0.1
    assert params.anchor_edge_distance_bp == 200
    assert params.mismatch_rate_multiplier == 10.0


def _mutate_every(seq: str, step: int) -> str:
    swap = {"A": "C", "C": "G", "G": "T", "T": "A"}
    return "".join(swap[c] if i % step == step // 2 else c for i, c in enumerate(seq))


def test_per_gene_mismatch_ceiling_drops_divergent_hit(tmp_path):
    # ~4% substitutions vs the target: kept with no ceiling (it is the
    # read's best hit, so the relative multiplier can't drop it), dropped
    # once TESTGENE-A has a 2% ceiling, kept again at 10%.
    fasta, meta = _write_anchors(tmp_path)
    fq = _write_fastq(tmp_path, {"r1": _mutate_every(TARGET_SEQ[100:900], 25)})

    def run(**kw):
        stats = SieveStats()
        reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                                 params=_params(tmp_path, **kw), stats=stats))
        return reads, stats

    reads, _ = run()
    assert len(reads) == 1 and 0.02 < reads[0].hits[0].mismatch_rate < 0.1
    reads, stats = run(max_mismatch_rate_by_gene={"TESTGENE-A": 0.02})
    assert reads == [] and stats.n_dropped_no_qualifying_alignment == 1
    reads, _ = run(max_mismatch_rate_by_gene={"TESTGENE-A": 0.10})
    assert len(reads) == 1


def test_hits_carry_anchor_and_read_coordinates(tmp_path):
    fasta, meta = _write_anchors(tmp_path)
    fq = _write_fastq(tmp_path, {"r1": TARGET_SEQ[200:800]})
    reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                             params=_params(tmp_path)))
    h = reads[0].hits[0]
    assert (h.ref_start, h.ref_end) == (200, 800)
    assert (h.query_start, h.query_end) == (0, 600)


def test_sieve_params_load_reads_optional_ceiling(tmp_path):
    p = tmp_path / "sieve.yaml"
    p.write_text("min_anchor_coverage: 0.1\nanchor_edge_distance_bp: 200\n"
                 "mismatch_rate_multiplier: 10.0\n")
    assert SieveParams.load(p).max_mismatch_rate_by_gene == {}
    p.write_text(p.read_text() + "max_mismatch_rate_by_gene:\n  HLA-DRB2: 0.06\n")
    assert SieveParams.load(p).max_mismatch_rate_by_gene == {"HLA-DRB2": 0.06}


# --- relative filter scope: per read segment vs read-wide (DRB1 next to a
# pseudogene on one long read) ---------------------------------------------

PSEUDO_SEQ = _random_seq(1500)


def _mutate(seq: str, every: int) -> str:
    """Substitute every `every`-th base (deterministic ~1/every divergence)."""
    swap = {"A": "C", "C": "G", "G": "T", "T": "A"}
    return "".join(swap[b] if i % every == every // 2 else b for i, b in enumerate(seq))


def _write_two_target_anchors(tmp_path: Path, decoy_seq: str) -> tuple[Path, Path]:
    fasta = tmp_path / "anchors2.fa.gz"
    with gzip.open(fasta, "wt") as fh:
        fh.write(f">TESTGENE-A*01:01\n{TARGET_SEQ}\n")
        fh.write(f">TESTGENE-P*01:01\n{PSEUDO_SEQ}\n")
        fh.write(f">TESTGENE-B*01:01\n{decoy_seq}\n")
    meta = tmp_path / "anchors2.meta.tsv.gz"
    with gzip.open(meta, "wt") as fh:
        fh.write("gene\tallele\trole\tsource\tcluster_size\tlength\n")
        fh.write(f"TESTGENE-A\tTESTGENE-A*01:01\ttarget\ttest\t1\t{len(TARGET_SEQ)}\n")
        fh.write(f"TESTGENE-P\tTESTGENE-P*01:01\ttarget\ttest\t1\t{len(PSEUDO_SEQ)}\n")
        fh.write(f"TESTGENE-B\tTESTGENE-B*01:01\tdecoy\ttest\t1\t{len(decoy_seq)}\n")
    return fasta, meta


def test_segment_scope_keeps_both_genes_on_one_long_read(tmp_path):
    # Perfect pseudogene segment, spacer, then the target gene at ~3%
    # divergence: read-wide best 0.0 sets a 0.0 bar the target can't clear.
    fasta, meta = _write_two_target_anchors(tmp_path, DECOY_SEQ)
    read_seq = PSEUDO_SEQ + _random_seq(2000) + _mutate(TARGET_SEQ, 33)
    fq = _write_fastq(tmp_path, {"r1": read_seq})

    seg = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                           params=_params(tmp_path, relative_filter_scope="segment")))
    whole = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                             params=_params(tmp_path, relative_filter_scope="read")))

    assert {h.gene for h in seg[0].hits} == {"TESTGENE-P", "TESTGENE-A"}
    assert {h.gene for h in whole[0].hits} == {"TESTGENE-P"}


def test_segment_scope_still_lets_an_overlapping_decoy_win(tmp_path):
    # The decoy is the target at ~3% divergence and the read IS the decoy:
    # on that segment the decoy (0.0) beats the target, so it is dropped.
    decoy = _mutate(TARGET_SEQ, 33)
    fasta, meta = _write_two_target_anchors(tmp_path, decoy)
    fq = _write_fastq(tmp_path, {"r1": decoy})

    stats = SieveStats()
    reads = list(sieve_fastq(fq, anchors_path=fasta, anchors_meta_path=meta,
                             params=_params(tmp_path, relative_filter_scope="segment"), stats=stats))

    assert reads == []
    assert stats.n_dropped_decoy_or_score_filter == 1


def test_default_relative_filter_scope_is_segment():
    assert SieveParams.load().relative_filter_scope == "segment"
