# Official evaluation record

The ISIC 2018 Task 3 evaluation was completed on 15 December 2026 UTC. The [protocol](../../PROTOCOL.md) records the training and scoring decisions, class counts, reviewed overlap candidates and team declarations. The [receipt](official/completed.json) records the input hashes, evaluator revision, temperature and timestamps.

## Verification

From the project root, run `python scripts/replay_cfed.py --output runs/review-01 --paper` with a new output directory. The [replay](../../scripts/replay_cfed.py) verifies the compressed archive after decompression and calls the metric functions in the [frozen evaluator](../../scripts/06_eval_test.py). It compares the full tables with [seed metrics](official/metrics_by_seed.csv) and [paired intervals](official/paired_intervals.csv).

The original [image exporter](../../scripts/05_export_official.py) used the project's Drive inventory and recorded a single evaluation. That exporter and the evaluator's command-line interface remain as provenance. The review workflow never opens the unblinding ledger.

## Scores and endpoints

Each of the 50 student fits and one ensemble contributes one row for each of 1,512 images. The 77,112 rows in `official/per_image_scores.csv.gz` are keyed by image, arm and seed. The seven score columns follow the order AKIEC, BCC, BKL, DF, MEL, NV and VASC. Students use raw FP32 logits. Ensemble E uses seed −1 and the log of the arithmetic mean of ten teacher probability vectors.

Classification uses the largest raw score. Balanced accuracy averages image-level recall over the represented classes. Balanced NLL averages class-specific mean log loss. Top-label ECE uses 15 equal-width bins after restoration of the development prior. The shared temperature for the one-hot controls is fitted to held-out development predictions. Macro AUROC uses one-versus-rest scores for all seven classes. The malignant group combines AKIEC, BCC and MEL.

The bootstrap uses 10,000 paired draws with seed 2026. Sampling a lesion retains every associated image with multiplicity. The same class-stratified draws apply to all arms and fitted seeds. Class intervals are pointwise. The primary comparison is M minus B1. The compact comparison remains descriptive because the pilot gate failed.

The 316 external-source images form a secondary subset. One image has no source value and remains in the primary analysis. In the historical overlap file, `review_status` records the initial flag and `decision` records the completed review.
