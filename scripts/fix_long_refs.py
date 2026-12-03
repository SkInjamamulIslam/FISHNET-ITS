#!/usr/bin/env python3
"""
fix_long_refs.py  -  CRABS tab file in, CRABS tab file out.
Rows with sequence length <= --max_len pass unchanged.
Longer rows are trimmed to the amplicon between the forward and reverse primer
(IUPAC aware, <= --max_mm mismatches, both strands, primers removed).
Long rows with no amplicon are dropped and listed in <out>.dropped.tsv.
"""
import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trim_its2_amplicon import amplicon, revcomp

ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--fwd", default="TGCGTCGATGAAGAACGCAG")
ap.add_argument("--rev", default="AGTRATATGCTTAARTTCAGCGG")
ap.add_argument("--max_len", type=int, default=1500)
ap.add_argument("--max_mm", type=int, default=4)
ap.add_argument("--min_amp", type=int, default=100)
a = ap.parse_args()

kept = trimmed = dropped = 0
with open(a.inp) as fi, open(a.out, "w") as fo, open(a.out + ".dropped.tsv", "w") as fd:
    for line in fi:
        p = line.rstrip("\n").split("\t")
        if len(p) != 11:
            continue
        seq = p[10].upper()
        if len(seq) <= a.max_len:
            fo.write(line if line.endswith("\n") else line + "\n"); kept += 1; continue
        res = amplicon(seq, a.fwd, a.rev, a.max_mm, False) or amplicon(revcomp(seq), a.fwd, a.rev, a.max_mm, False)
        if res and len(res[0]) >= a.min_amp:
            p[10] = res[0]
            fo.write("\t".join(p) + "\n"); trimmed += 1
        else:
            fd.write(f"{p[0]}\t{p[9]}\t{len(seq)}\n"); dropped += 1
print(f"kept as is: {kept}   trimmed to amplicon: {trimmed}   dropped (no amplicon): {dropped}")
