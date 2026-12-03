#!/usr/bin/env python3
"""Build the 50/50 training reference: every record as (a) the full ITS2_for1 -> ITS2_28S2_RADS
amplicon and (b) the read window actually covered by the field data (ITS2_for1 -> ITS2_Anad_rev2,
first ~191 bp). The window is measured from a vsearch --usearch_global run of the field reads
against the full-length reference (userfields query+target+id+ql+tl+tilo+tihi+qstrand)."""
import pandas as pd, numpy as np, sys
D = "20261115"
hits, ref_in, ref_out = (sys.argv[1:4] if len(sys.argv) == 4 else
    ("cat_vs_ref2.tsv", "its_references_final_v2.txt", f"its_references_mixed_{D}.txt"))
v = pd.read_csv(hits, sep="\t", header=None, names="q t id ql tl tilo tihi strand".split()).drop_duplicates("q")
v = v[v.id >= 95]
lead = v.tilo.median(); tail = (v.tl - v.tihi).median(); span = int(np.percentile(v.tihi - v.tilo + 1, 90)) + 20
print(f"reads n={len(v)} median len={v.ql.median()} | window start={lead} dist-from-3'={tail} | fragment length={span}")
ref = pd.read_csv(ref_in, sep="\t", header=None, dtype=str); s = ref[10]
if lead <= 20:   mode = "5prime"; frag = s.str[:span]
elif tail <= 20: mode = "3prime"; frag = s.str[-span:]
else:
    mode = "interior"; rs = (v.tilo / v.tl).median(); re_ = (v.tihi / v.tl).median()
    frag = s.apply(lambda x: x[int(len(x) * rs):int(len(x) * re_) + 10])
print("anchor:", mode)
fr = ref.copy(); fr[10] = frag; fr[0] = fr[0] + "_frag"; fr = fr[fr[10].str.len() >= 100]
out = pd.concat([ref, fr]).sample(frac=1, random_state=42)
out.to_csv(ref_out, sep="\t", header=False, index=False)
print(f"full={len(ref)} fragments={len(fr)} total={len(out)} species={out[9].nunique()} frag lengths {fr[10].str.len().min()}-{fr[10].str.len().max()}")
