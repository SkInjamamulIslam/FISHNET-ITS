#!/usr/bin/env python3
"""
trim_its2_amplicon.py
In-silico PCR on a CRABS-format FASTA: keep only the region between the forward
primer and the reverse primer (IUPAC aware, mismatches allowed, both strands checked).
Headers are kept unchanged. Records with no amplicon go to <out>.noamplicon.tsv.

Defaults are Royce's ITS2 primers:
  ITS2_for1       TGCGTCGATGAAGAACGCAG        (5.8S)
  ITS2_28S2_RADS  AGTRATATGCTTAARTTCAGCGG     (28S, reverse)

Usage:
  python trim_its2_amplicon.py --in crabs_its2_06.11.2026.fasta \
      --out crabs_its2_amplicon_06.11.2026.fasta            # primers removed (default)
  add --keep_primers if the query reads still carry the primers
"""
import argparse
import sys
import textwrap

IUPAC = {"A": "A", "C": "C", "G": "G", "T": "T", "R": "AG", "Y": "CT", "S": "CG", "W": "AT",
         "K": "GT", "M": "AC", "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT"}
COMP = str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN")


def revcomp(s):
    return s.translate(COMP)[::-1]


def best_hit(seq, primer, max_mm):
    """Return (mismatches, start) of the best primer site, or None."""
    sets = [IUPAC[c] for c in primer]
    n, best = len(primer), None
    for i in range(len(seq) - n + 1):
        mm = 0
        for j in range(n):
            if seq[i + j] not in sets[j]:
                mm += 1
                if mm > max_mm:
                    break
        else:
            if best is None or mm < best[0]:
                best = (mm, i)
                if mm == 0:
                    break
    return best


def amplicon(seq, fwd, rev, max_mm, keep_primers):
    rev_rc = revcomp(rev)
    f = best_hit(seq, fwd, max_mm)
    if f is None:
        return None
    r = None
    sub_start = f[1] + len(fwd)
    hit = best_hit(seq[sub_start:], rev_rc, max_mm)
    if hit is None:
        return None
    r = (hit[0], hit[1] + sub_start)
    if keep_primers:
        return seq[f[1]: r[1] + len(rev)], f[0], r[0]
    return seq[sub_start: r[1]], f[0], r[0]


def read_fasta(path):
    name, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n\r")
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks)
                name, chunks = line[1:], []
            elif line.strip():
                chunks.append(line.strip())
    if name is not None:
        yield name, "".join(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fwd", default="TGCGTCGATGAAGAACGCAG")
    ap.add_argument("--rev", default="AGTRATATGCTTAARTTCAGCGG")
    ap.add_argument("--max_mm", type=int, default=3)
    ap.add_argument("--keep_primers", action="store_true")
    ap.add_argument("--min_len", type=int, default=100)
    args = ap.parse_args()

    kept, failed, lens = 0, [], []
    with open(args.out, "w") as fo, open(args.out + ".amplicon_report.tsv", "w") as rep:
        rep.write("accession\tstrand\tfwd_mismatch\trev_mismatch\tamplicon_len\n")
        for hdr, seq in read_fasta(args.inp):
            seq = seq.upper()
            res, strand = amplicon(seq, args.fwd, args.rev, args.max_mm, args.keep_primers), "+"
            if res is None:
                res, strand = amplicon(revcomp(seq), args.fwd, args.rev, args.max_mm, args.keep_primers), "-"
            if res is None or len(res[0]) < args.min_len:
                failed.append(hdr)
                continue
            amp, fm, rm = res
            fo.write(">" + hdr + "\n" + "\n".join(textwrap.wrap(amp, 80)) + "\n")
            rep.write(f"{hdr.split(';')[0]}\t{strand}\t{fm}\t{rm}\t{len(amp)}\n")
            kept += 1
            lens.append(len(amp))

    if failed:
        with open(args.out + ".noamplicon.tsv", "w") as fo:
            fo.write("\n".join(failed) + "\n")
    lens.sort()
    print(f"amplicons : {kept}  -> {args.out}")
    if lens:
        print(f"length    : min {lens[0]}  median {lens[len(lens)//2]}  max {lens[-1]}")
    print(f"no amplicon: {len(failed)}" + (f"  -> {args.out}.noamplicon.tsv" if failed else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
