# CFED confirmatory protocol

Status: LOCKED for official evaluation, 2026-12-15. The primary comparison, data partitions and training recipe are frozen before the ten full-development teacher fits.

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
The audit compared 43 CSV exports containing readable ISIC image IDs with the official test manifest. None contained a matching ID. Two per-class summaries omit image IDs by design. Their underlying exports, b2-conditional-pilot/20261212T111718941498Z/oof_predictions.csv and ham-class-balanced-calibration-oof/20261213T042402872106Z/oof_image_nll.csv, each contained 752 distinct image IDs and zero matches to the 1,512 official test IDs. The archived duty00 manifest (a3a4a22) and fork manifest (ec07cc8) have identical bytes. Their 7,027 training, 1,503 validation and 1,485 test IDs are disjoint from the official 1,512 IDs. The revised manifest at e02aee0 also has zero overlap in each split (7,027 train, 751 validation, 752 calibration and 1,485 test). The reference was the official test supplement with SHA-256 a64317b08f64f29daadde9431cb6cb64215ffa6ce31106243d076a8199b87428. These findings apply to the inspected artifacts. The audit found no evidence of prior scoring on the official test in those artifacts. On 2026-12-14 the project requester stated in writing that the official set had not been used and authorized its use for final evaluation. The recorded statement covers the requester. At the development lock, separate member declarations were not on file.

## 3. Development set and folds
HAM10000: 10,015 images from 7,470 lesions. Zero development images excluded.
Exact matches: 0. Perceptual candidates reviewed: 349. All were judged different.
Review evidence: experiments/cfed/prelock/reviewed_pairs.csv and experiments/cfed/prelock/confirmed_development_exclusions.csv.
Two partitions of five lesion-grouped folds. Pilot hold-out: partition 0, fold 4.
Development folds SHA-256: 248fae495d7857a275bec64a6536bfae607f60add68c654e74e5c31e25200a13

## 4. Pilot decisions
Lambda: 0.5. Compact learning rate: 0.001.
M minus B1 pilot BA: +5.665 pp.
M minus B1 pilot balanced NLL: -0.84635.
CM minus C1 pilot BA: -1.716 pp.
G1a passed. H1 is primary. G1b failed. The compact improvement claim is not advanced.

## 5. Training and arms
Full G1a matrix planned. No budget cuts applied at the training lock.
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
Cross-fit target temperature on development data. Pool probabilities across two held-out teachers for M and eight in-sample teachers for A-in. Use partition 0 for the five calibration folds. In each fit, estimate the prior and temperature on the other four folds, then apply both to the held fold for both arms. Fit the deployment temperature using all honest development predictions. The pilot estimated a shared prior from its 8,038 training images.

## 6. Subsets and metrics
Tail mean recall: akiec, df, vasc. Malignant mean recall: mel, bcc, akiec.
Also report malignant-versus-benign AUROC, histopathology-confirmed images, and images
from sources absent in development. S4 comprises the 316 images labelled external. The remaining images comprise 1,195 with known development sources and one with missing source. All 1,512 contribute to the primary endpoint. The external designation does not identify individual institutions.
S4 membership: experiments/cfed/s4-source-audit/s4_image_ids.csv (SHA-256 1acf409bae9de6365b8501874ce091a0b3f7e6798e2959ccd83d7c49472e8378).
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
Evaluation script: scripts/06_eval_test.py. Git commit: e02aee08c1e6df840aa9254efc1e701dafb48292.
The 1,512 official images are designated for a single final evaluation. S4 remains secondary. The development training lock permits only HAM development fits and target construction. The frozen evaluator requires the plan’s separate team-declaration condition before official unblinding. Record any subsequent authorization as a new revision preserving the training commit and its protocol hash.

## 9. Deviations
2026-12-14: Development training was authorized on the requester’s written statement. The individual-declaration precondition remains in force for confirmatory scoring. The test is unopened for CFED model scoring at this training lock, according to the project requester.

2026-12-15: Before the official CFED export and scoring, the requester confirmed in writing that every team member had individually confirmed by message or in writing that they had not scored their model outputs on the official 1,512-image set. The requester authorized export and scoring. The source recorded here is the requester’s attestation of those confirmations. Individual messages were not independently inspected or copied into this repository. The prior development lock remains at e792f1d46c53600035829a76d5a511ea270804bb. The endpoints, arms, seeds, subsets, analysis and evaluator are those selected before development training.

## Evaluation settings

The HAM10000 metadata (Harvard Dataverse file 4338392) matched all 10,015 development image and lesion ID pairs. See experiments/cfed/s4-source-audit/s4_source_audit.json. First-tier arms are listed below. Tier 2 is optional under the budget rule.

```cfed-lock
{
  "status": "locked",
  "requester_confirmed_official_set_unused": true,
  "team_declarations_complete": true,
  "evaluator_commit": "e02aee08c1e6df840aa9254efc1e701dafb48292",
  "additional_arms": [
    "B0",
    "B1-long",
    "Ab2",
    "Ab3"
  ],
  "development_sources": ["rosendahl", "vidir_modern", "vidir_molemax", "vienna_dias"]
}
```
