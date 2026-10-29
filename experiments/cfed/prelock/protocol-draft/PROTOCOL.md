# CFED confirmatory protocol

Status: DRAFT. Team declarations and the frozen evaluation commit are pending.

## 1. Primary endpoint
Difference in image-level balanced accuracy, M minus B1, in percentage points.
Average correctness over matched training seeds before computing class recalls.
M and B1 use the same ConvNeXt-Tiny architecture and one forward pass per test image.

## 2. Official test set
ISIC 2018 Task 3 official test: 1,512 images.
Class counts: akiec 43, bcc 93, bkl 217, df 44, mel 171, nv 909, vasc 35.
Test manifest SHA-256: de8a4124b8423a6c2c4c9a3e3fc5a4e46193b9a03c80fed65cb2446494f34002
Test image archive SHA-256 recorded at audit: aa90bd5308259bf5fdcc6048b09dd70416d527d1200e5148aef8ae94f8678b60
Pre-lock access included label counts, identifier checks, and visual overlap review.
Team history of scoring model outputs on this specific set: pending written declarations.

## 3. Development set and folds
HAM10000: 10,015 images from 7,470 lesions. Zero development images excluded.
Exact matches: 0. Perceptual candidates reviewed: 349. All were judged different.
Review evidence: ../reviewed_pairs.csv and ../confirmed_development_exclusions.csv.
Two partitions of five lesion-grouped folds. Pilot hold-out: partition 0, fold 4.
Development folds SHA-256: 248fae495d7857a275bec64a6536bfae607f60add68c654e74e5c31e25200a13

## 4. Pilot decisions
Lambda: 0.5. Compact learning rate: 0.001.
M minus B1 pilot BA: +5.665 pp.
M minus B1 pilot balanced NLL: -0.84635.
CM minus C1 pilot BA: -1.716 pp.
G1a passed. H1 is primary. G1b failed. The compact improvement claim is not advanced.

## 5. Training and arms
Full G1a matrix planned. No budget cuts applied in this draft.
Ten ConvNeXt-Tiny teachers: one per partition and held-out fold, 80% development lesions per fit.
M uses two held-out teachers per image and eight views. A-in uses in-sample teachers
with the same lambda and target temperature. Targets are fixed across student seeds.
E averages the ten teachers' balanced posteriors.
Student seeds 0–4: B0 (CE), B1 (LA-CE), B2 (Hinton KD), A-in, M, C1, CM.
B2 uses 0.1 LA-CE and 0.9 temperature-scaled KL, with KD temperature 4.
C1 and CM use MobileNetV3-Large. B1-long uses 40 epochs and seeds 0–2.
Ab1: lambda 0.9 and 1.0, three seeds each. Ab2: one repeat and one view, three seeds.
Ab3: target temperature 1, three seeds, only if |T* - 1| > 0.1.
Ab4 (image-level folds) and Ab5 (LA-focal) are tier 2.
Base recipe: 224 px, ImageNet normalization, AdamW, effective batch 32, weight decay 0.01,
drop rate 0.2, mixed precision, two warm-up epochs, cosine decay, 20 fixed epochs.
ConvNeXt learning rate 0.0001. Use final weights. Compute priors within each training fit.
Cross-fit target temperature on development data.

## 6. Subsets and metrics
Tail mean recall: akiec, df, vasc. Malignant mean recall: mel, bcc, akiec.
Also report malignant-versus-benign AUROC, histopathology-confirmed images, and images
from sources absent in development. Document unavailable subset metadata.
BCN and HIBA are secondary external cohorts previously used by the team.
Primary metric: balanced accuracy. Secondary: macro-F1, macro OVR AUROC, balanced NLL,
15-bin top-label ECE, per-class recall and sample SD across seeds.
For one-hot models, also report calibration metrics using the cross-fitted temperature.

## 7. Statistics and interpretation
Use 10,000 paired class-stratified lesion-bootstrap draws, identical across compared
arms, with percentile 95% intervals. Report individual seed results and sample SD.
Fixed confirmatory sequence at 5%: R1, then R2, then R3, subject to the pilot gate.
R1: claim higher BA at equal inference cost only if the lower bound of M minus B1 exceeds zero.
R2: attribute an incremental gain to cross-fitting only if R1 passes and the lower
bound of M minus A-in exceeds zero. Otherwise the causal attribution is unsupported.
R3: compact improvement requires the lower bound of CM minus C1 above zero and all
preceding requirements. The pilot compact gate failed. Report compact results descriptively.
For CM minus B1 the prespecified non-inferiority margin is -2.0 pp.
R4: descriptive retention ratio; omit it if the interval for E minus B1 includes zero.
Follow the plan's resolution rule for effects below about 1.5 pp.
Report in the abstract any class recall decrease for M versus B1 exceeding 5 pp
with an interval excluding zero.

## 8. Evaluation and provenance
Evaluate the official test once with the frozen script. Save per-image scores for every arm and seed.
Evaluation script: scripts/06_eval_test.py. Git commit: PENDING.
Before lock: collect each member's declaration, record the evaluator commit, commit the
final protocol and record its SHA-256 in the repository README.

## 9. Deviations
Append dated deviations after lock, including any post-unblinding bug fix and affected arms.
