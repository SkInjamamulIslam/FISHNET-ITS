# FISHNET-ITS

Deep-learning taxonomic classifier for fish nuclear **ITS2** eDNA metabarcoding, built with the same architecture and workflow as [FISHNET-META](https://github.com/SkInjamamulIslam/FISHNET-META) (12S): sequences are converted to frequency chaos game representation (FCGR) k-mer images and classified by a multi-output CNN with one softmax head per rank (kingdom to species). Ten models (one per cross-validation fold) are averaged at prediction time, and labels are decoded hierarchically with a probability threshold so that low-confidence ranks are reported as `Unclassified` instead of being forced.

Developed for Fisheries and Oceans Canada (DFO) to identify Alewife (*Alosa pseudoharengus*) and other diadromous and freshwater fishes in Atlantic Canada from ITS2 amplicon reads.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24727667.svg)](https://doi.org/10.5281/zenodo.24727667)

---

## Marker and primers

| Amplicon | Forward | Reverse | Length |
|---|---|---|---|
| Full ITS2 (reference) | ITS2_for1 `TGCGTCGATGAAGAACGCAG` | ITS2_28S2_RADS `AGTRATATGCTTAARTTCAGCGG` | 600–720 bp |
| ITS_fish_segment 1 (field reads) | ITS2_for1 `TGCGTCGATGAAGAACGCAG` | ITS2_Anad_rev2 `GGTCTKMAYTTAGGGGGACGRAGG` | ~150–200 bp |

Input reads must be **primer-trimmed inserts** in the forward orientation (as produced by standard amplicon pipelines). The model was trained on both amplicons, so either can be classified.

## Repository layout

```
FISHNET-ITS/
├── scripts/
│   ├── train_models_its.py            10-fold CV trainer (CNN, FCGR k-mers, augmentation)
│   ├── classify_unknown_its.py        ensemble classifier for unknown FASTA
│   ├── build_mixed_ref_20261115.py    builds the 50/50 full-amplicon + read-window reference
│   ├── fix_long_refs.py               trims full-rDNA records to the amplicon
│   ├── trim_its2_amplicon.py          IUPAC primer search / in-silico PCR helpers
│   ├── run_its_cv_20261115.sh         SLURM array used for training
│   └── run_classify_20261115.sh       SLURM job for classification
├── reference/
│   └── its_references_mixed_20261115.txt   training reference (CRABS tab format)
├── benchmarks/
│   ├── cv_summary_k8_20261115.csv          10-fold CV, selected model
│   ├── cv_summary_k6_20261115.csv          10-fold CV, k = 6 alternative
│   ├── field_test_agreement_with_RDP.csv   field benchmark summary
│   └── field_test_vs_RDP_20261118.xlsx     per-OTU and per-species comparison
├── models_20261115/k8/ITS_CV/        ← download from Zenodo (not in git)
│   ├── models/CNN_k8_fold0..9.keras, BEST_METHOD_k8.json
│   ├── parsed_files/taxonomy_tree.pkl, folds.tsv
│   └── results/cv_summary_k8.csv, cv_fold_metrics.csv, holdout_predictions_fold*.tsv
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Installation

```bash
git clone https://github.com/SkInjamamulIslam/FISHNET-ITS.git
cd FISHNET-ITS
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# trained models + taxonomy tree (~2 GB) from Zenodo:
wget https://zenodo.org/records/24727667/files/models_20261115.tar.gz
tar xzf models_20261115.tar.gz          # creates models_20261115/k8/ITS_CV/
```

Tested with Python 3.11, TensorFlow 2.21 / Keras 3.14 on an NVIDIA A100 (training) and on CPU (classification of a few thousand reads).

## Classify your reads

```bash
export BASE_PATH=$PWD/models_20261115/k8/ITS_CV
python scripts/classify_unknown_its.py \
    --input my_reads.fasta --k 8 --method CNN --fold all \
    --min-prob 0.4 --out-prefix results/my_reads
```

| Option | Meaning |
|---|---|
| `--fold all` | average all 10 fold models (recommended); `best` or `0`–`9` use one model |
| `--min-prob 0.4` | ranks with probability below this are reported as `Unclassified`; children of an unclassified rank are also unclassified |
| `--fish-only` | restrict decoding to fish classes (Actinopteri, Chondrichthyes, Hyperoartia, Myxini, Cladistia, Holostei, Elasmobranchii, Sarcopterygii); leave off to see non-fish and false positives |
| `--min-prob-map` | per-rank thresholds, e.g. `genus:0.5,species:0.6` |

Output `results/my_reads.csv` has one row per sequence with `<rank>_label` and `<rank>_prob` for the seven ranks. 8,701 reads take ~3 min on one GPU with all ten models.

## Reference database

`reference/its_references_mixed_20261115.txt` is in CRABS tab format (accession, name, taxid, kingdom, phylum, class, order, family, genus, species, sequence). It contains **10,348 records** (5,160 species): 7,244 fish records from 2,057 species (NCBI via CRABS, in-silico PCR with the primers above, ≤4 mismatches, plus 469 tissue-derived amplicons from DFO), and 3,104 non-fish records (Viridiplantae 1,576, Fungi 1,216, other Metazoa) kept as negative label space. Every record is present twice: as the full ITS2_for1–28S2_RADS amplicon and as the first 191 bp (the ITS2_for1–ITS2_Anad_rev2 window), so the model learns both read lengths. Full-rDNA GenBank records (>1,500 bp) were trimmed to the amplicon with `fix_long_refs.py`; records without both primer sites were dropped.

## Training

```bash
python scripts/train_models_its.py --input reference/its_references_mixed_20261115.txt \
    --k 8 --method CNN --folds 10 --epochs 60 --batch_size 128 \
    --fold_ids 0 --augment 5 --patience 10        # one fold; use the SLURM array for all 10
```

Folds are stratified by genus (rare genera pooled); 10 % of each training fold is used for validation with early stopping on species accuracy. `--augment 5` adds five noisy copies of every training sequence per epoch (2 % substitutions, 1 % indels, up to 5 % end trimming) to mimic sequencing error. Each fold trains in 40–50 min on an A100 (k = 8).

## Benchmarks

### 10-fold cross-validation (model 20261115, k = 8, all taxa)

| Rank | Accuracy | Macro-F1 |
|---|---|---|
| Kingdom | 0.998 | 0.887 |
| Phylum | 0.997 | 0.898 |
| Class | 0.993 | 0.896 |
| Order | 0.972 | 0.893 |
| Family | 0.963 | 0.864 |
| Genus | 0.905 | 0.779 |
| Species | 0.697 | 0.483 |

k = 6 trained the same way is 3–6 points lower at every rank (`benchmarks/cv_summary_k6_20261115.csv`). Because the full and read-window copies of a record can fall in different folds, these CV figures are optimistic; the field benchmark below is the independent test.

### Field benchmark: 8,701 eDNA OTUs (Atlantic Canada, ITS_fish_segment 1)

Agreement with an RDP classifier trained by DFO on a regional catalogue (7,895 OTUs classified by both):

| Rank | Agreement, all OTUs | Agreement where RDP bootstrap ≥ 0.8 |
|---|---|---|
| Class | 99.3 % | 99.5 % |
| Order | 90.0 % | 99.3 % |
| Family | 89.8 % | 99.5 % |
| Genus | 83.1 % | 99.1 % |
| Species | 79.1 % | 92.8 % |

Target and co-occurring species (RDP count → FISHNET-ITS agreement): *A. pseudoharengus* 3,315 → 99.9 %, *A. aestivalis* 541 → 98.7 %, *Morone saxatilis* 1,170 → 72 %, *M. americana* 217 → 99.5 %, *Micropterus dolomieu* 484 → 97 %, *Perca flavescens* 172 → 94 %, *Fundulus diaphanus* 60 → 90 %, *Salvelinus fontinalis* 261 → 69 %. Where the two disagree, FISHNET-ITS tends to give the regionally plausible call (RDP's *Dicentrarchus labrax* → *M. saxatilis*; RDP's *Anguilla anguilla* → *A. rostrata*) and leaves divergent reads with no close reference as `Unclassified` rather than assigning them a local name. *A. sapidissima* is the weak point for every method (≈50 % agreement): the three *Alosa* species are hard to separate on the 170 bp segment. Full per-OTU tables are in `benchmarks/field_test_vs_RDP_20261118.xlsx`.

### Why the reference contains two read lengths

An earlier model trained on the full 600–720 bp amplicon alone classified full-length references almost perfectly in CV (DFO tissue amplicons held out: 0.996 species accuracy) but failed on the 170 bp field reads: *Morone*, *Micropterus*, *Salvelinus* and *Perca* were pushed onto exotic Serranidae labels (genus agreement with RDP 43 %). FCGR images of a 170 bp fragment and of a 650 bp amplicon are different objects; the model has to see the length it will classify. Adding the read-window copy of every reference raised genus agreement to 83 % and removed the exotic calls entirely. The general rule for FCGR classifiers: train on the same region and approximately the same length as the reads you will classify.

## Limitations

- Species-level calls within *Alosa* (shad vs. alewife vs. blueback) should be treated with caution; use genus-level counts or a species threshold of 0.6+ for *A. sapidissima*.
- Taxa absent from the reference (e.g. *Anoplopoma fimbria*, *Cottus ricei* in the field test) cannot be identified and will be `Unclassified` or assigned to the nearest reference taxon with low probability; add regional tissue sequences to the reference and retrain for new study areas.
- Reads should be in forward orientation; the classifier does not reverse-complement input.

## Citation

Islam SI, Steeves R, van den Heuvel MR (2026). FISHNET-ITS: a deep-learning taxonomic classifier for fish nuclear ITS2 eDNA metabarcoding. v1.0.0. Zenodo. https://doi.org/10.5281/zenodo.24727667

See also FISHNET-META for the 12S classifier and the description of the FCGR-CNN approach.

## License

MIT. Reference sequences retain the terms of their sources (NCBI GenBank; DFO tissue amplicons released with permission).
