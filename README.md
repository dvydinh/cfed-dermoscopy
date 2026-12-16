# Cross-fitted evidence distillation for seven-class dermoscopy

CO3133 Deep Learning and Applications

[Manuscript](paper/cfed.tex) | [Reproduction notebook](notebooks/CFED-00-Reproduce.ipynb) | [Protocol](PROTOCOL.md) | [Official results](experiments/cfed/official/paired_intervals.csv) | [Data and attribution](THIRD_PARTY.md)

CFED trains a classifier on a mixture of recorded labels and probabilities estimated by teachers that held out every image of the corresponding lesion. On 1,512 ISIC 2018 Task 3 test images from 1,223 lesions, CFED reached **79.64% balanced accuracy** versus **76.13%** for the same ConvNeXt-Tiny trained with one-hot logit adjustment. Each student uses one forward pass. The reported scores average individual models over five matched seeds.

| Paired comparison | BA difference in pp | 95% lesion interval | Interpretation |
| --- | ---: | ---: | --- |
| M − B1 | +3.51 | [1.74, 5.31] | Primary comparison at equal inference operation count |
| M − A-in | +1.75 | [0.30, 3.19] | Two held-out teachers versus eight in-sample teachers |
| M − B2 | +5.74 | [3.71, 7.81] | Conventional temperature-4 distillation control |
| CM − C1 | +3.18 | [1.68, 4.77] | MobileNetV3-Large comparison, descriptive after the failed compact pilot |
| CM − B1 | +0.08 | [−2.55, 2.73] | Non-inferiority at −2 pp remains unresolved |
| E − B1 | +0.39 | [−1.35, 2.15] | Ten-teacher ensemble, retention ratio omitted by design |

**Trade-offs.** Melanoma recall rose 7.13 pp and nevus recall fell 2.07 pp. Teacher training and five M fits consumed 4.899 timed GPU-hours versus 1.865 for five B1 fits. The intervals condition on the fitted models. The teacher count varies with exposure, so M versus A-in compares two complete recipes. This is an image classification study without clinical validation.

## 1. Verify the result on CPU

Run from the repository root or the extracted review ZIP. Python 3.12 is the reference interpreter. The optional pinned replay environment is in `requirements-cfed-lock.txt`. After installing the dependencies, replay requires no network, credentials, image archives or model downloads.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/replay_cfed.py --output runs/review-01 --paper
```

Use a new output directory for each run. To validate without keeping files, use `python scripts/replay_cfed.py`. The script checks the locked hashes, reconstructs eight target arrays from ten teacher exports, cross-checks 60 fit records, and reruns the frozen metric and bootstrap functions on 77,112 archived predictions. It compares 153 arm/seed/subset rows and 13 intervals with the originals. It does not call the single-use scoring entry point. Expect seconds to a few minutes on CPU.

The output contains per-seed metrics, class recalls, confusion matrices, matched errors, highest-loss cases and a complete manuscript source directory. In Overleaf, add the contents of `paper/` from that directory to the official [Springer LNCS template](https://www.overleaf.com/latex/templates/springer-lecture-notes-in-computer-science/kzwwpvhwnvfj), select `cfed.tex` and use BibTeX with `splncs04`. The class and bibliography style come from Springer.

For Colab, open [notebook 00](notebooks/CFED-00-Reproduce.ipynb) on a CPU runtime and supply the review ZIP when prompted. It also runs from the repository or its notebooks directory. Only upload a package you trust. No Drive mount or GitHub token is needed.

## 2. Understand the experiment

1. Use the frozen [HAM10000 partitions](experiments/cfed/folds.csv). Both partitions group all views of each lesion. The [pilot](experiments/cfed/prelock/pilot/pilot_scores.csv) reserved fold 4 of partition 0, then the final training stage used all 10,015 images.
2. Fit five ConvNeXt-Tiny teachers per partition. Each sees the other four folds. An image gets two held-out predictions across partitions. Each prediction averages probabilities across eight rotations and reflections.
3. In each calibration fold, fit the temperature on out-of-fold evidence from the other folds and estimate their prior. Scale log evidence before adding the log prior. Mix this posterior equally with the recorded one-hot label.
4. Train M with soft-target logit-adjusted cross-entropy. B1 uses the same architecture, schedule and one-hot targets. Classify with the largest raw student logit. Metadata never enters the network.
5. The locked evaluation resamples whole lesions within each class 10,000 times, with shared draws across seeds and methods. The official predictions and labels are now public to anyone with this package. Future variants require separate validation.

B0 uses ordinary cross-entropy. B1-long doubles the schedule. A-in shares M's calibration and mixture weight but uses the eight teachers trained on each lesion. B2 combines hard-label supervision with temperature-scaled KL. C1 and CM repeat B1 and M with MobileNetV3-Large. Ab1 changes the teacher weight to 0.9 or 1.0, Ab2 uses one partition and one view, and Ab3 fixes the target temperature to one.

## 3. Training and weights

Obtain the 2018 Task 3 training images from [ISIC](https://challenge.isic-archive.com/data/#2018) or [HAM10000](https://doi.org/10.7910/DVN/DBW86T). Extract one copy of each ISIC image under a single directory. The same ISIC page provides the separate 1,512-image test archive and metadata. Both use CC BY-NC terms. See [third-party notices](THIRD_PARTY.md). The two raw image archives are unnecessary for replay.

For training on Linux, install a compatible [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/) for CUDA, then run the following commands. The first fit may download public pretrained weights. The training runs used NVIDIA L4, PyTorch 2.14.1+cu130, CUDA 13.0, timm 1.0.32, BF16, batch 32 and two workers. Each training configuration and checkpoint link is in [runs.jsonl](experiments/cfed/runs.jsonl).

```bash
python -m pip install -r requirements-cfed-training.txt
python -m pytest -q tests/test_cfed_training.py tests/test_cfed_evaluator.py
python scripts/train_cfed.py --images /path/to/HAM10000 --output runs/pair --runs B1_s0 M_s0
```

The pair reuses the archived teacher evidence and takes about 45 minutes of training on the study L4. To rebuild all 10 teachers and 50 students from images, run **one** full queue instead.

```bash
python scripts/train_cfed.py --images /path/to/HAM10000 --output runs/full --runs all
```

Alternatively run `--runs teachers` followed by `--runs students --fresh-teachers` with the same output path. The study measured 23.12 GPU-hours in training epochs alone. Allow extra time for downloads, teacher exports and checkpoint I/O. Repeating the identical command resumes at an epoch boundary. Use a different output path for changed recipes or environments. Training uses the archived configuration records, without reading official scores. The portable trainer consolidates the original Colab routines. New fits can differ across hardware and software versions.

The first command below lists the original Drive links and hashes. Download the selected files under their original names before running the verification command. The checker reads only weight files matching the archived SHA-256. Reviewer access depends on the owner's Drive permissions.

```bash
python scripts/check_cfed_weights.py --runs M_s0 CM_s0 teachers
python scripts/check_cfed_weights.py --directory /path/to/weights --runs M_s0 CM_s0 teachers
python scripts/predict_cfed.py --checkpoint /path/to/weights/M_s0.pt --images /path/to/research-images --output runs/research-scores.csv
```

Use `--runs all` to verify all 60 files. The inference command exports raw logits in the recorded class order for separate research images. It defaults to CPU. Pass `--device cuda` to use a GPU.

## 4. Evidence and provenance

| Paper item | Source under `experiments/cfed/` | Producer and revision |
| --- | --- | --- |
| Data card and training settings | `development-report/diagnostic_reference.csv`, `runs.jsonl` | `cfed_report.py` from development records at `e792f1d` |
| Method diagram | `folds.csv`, `prelock/pilot/`, `evidence/` | `paper/cfed.tex` and `cfed_targets.py` implementing the `e792f1d` design |
| Teacher confidence (D1) | `evidence/teacher_*.npz`, `development-report/D1_by_class.csv` | `cfed_targets.py` and `cfed_report.py`, training lock `e792f1d` |
| Main results, contrasts, seeds, ablations, subsets and calibration | `official/per_image_scores.csv.gz`, `official/test_manifest.csv` | `06_eval_test.py` at `e02aee0`, then `cfed_report.py` |
| Recall and error analysis | `official/`, replayed `confusion_by_seed.csv` and `largest_M_losses.csv` | Evaluator `e02aee0` under lock `9d0398c`. The illustrated cases are supplied as a fixed PDF |
| Inference cost and accuracy plot | `efficiency/{cpu,gpu}.csv`, `official/metrics_by_seed.csv` | Original timing records, notebook 08 and `cfed_report.py` |
| Training cost | `runs.jsonl`, `development-report/checkpoint_inventory.csv` | Timed epochs from `e792f1d`, excluding pilot and export |

The revision column identifies the source experiment. The post-evaluation replay and reporting scripts belong to this review snapshot. The review ZIP includes `SHA256SUMS.txt` for file-level provenance. Run `sha256sum -c SHA256SUMS.txt` from its extracted root.

- **Training lock** `e792f1d46c53600035829a76d5a511ea270804bb`
- **Evaluator** `e02aee08c1e6df840aa9254efc1e701dafb48292`
- **Evaluation lock** `9d0398c4ba21fd6c598c6b9462c81ea235e8908a`
- **Evaluation receipt** [completed.json](experiments/cfed/official/completed.json)

CFED protocol SHA-256: 59196395249459ab7a0925fbe4259542d8e2a7f4fbf39f16346e2e5d344bd529

### Verification scope

The focused tests check fold isolation and support (U1), loss/gradient/prior identities (U2–U5), teacher training-ID digests (U6), synthetic temperature recovery (U8), scoring and the bootstrap (U9–U10), synthetic single-use guards (U12) and numerical identities (U13). U7 and U11 read the original permutation and eight-update repeatability records. To repeat U6 directly on the ten stored training-lesion lists, use the weight checker with `--runs teachers`.

## 5. Notebook workflow

The saved outputs were generated by running the review cells on CPU against the archived results. These notebooks reconstruct the study workflow. They do not contain the original live Colab sessions. Each notebook opens independently from the repository or the review ZIP.

| Notebook | Review output | Optional replication |
| --- | --- | --- |
| [00 Reproduce](notebooks/CFED-00-Reproduce.ipynb) | Scores, intervals, errors and manuscript files | Export the regenerated tables and figures |
| [01 Pilot](notebooks/CFED-01-Pilot.ipynb) | Model selection and pilot decisions | Four teachers and twelve students |
| [02 Teachers](notebooks/CFED-02-Teachers.ipynb) | Fold support and evidence hashes | Ten teachers and eight-view exports |
| [03 Targets](notebooks/CFED-03-Targets.ipynb) | Eight target arrays and class diagnostics | CPU reconstruction |
| [04 Students](notebooks/CFED-04-Students.ipynb) | Training records and target assignments | B0, B1, B2, A-in, M, C1 and CM on five seeds |
| [05 Longer baseline](notebooks/CFED-05-B1-long.ipynb) | Schedule and training time | Three 40-epoch fits |
| [06 Mixture weights](notebooks/CFED-06-Ab1.ipynb) | Losses by seed and teacher weight | Six fits at weights 0.9 and 1.0 |
| [07 Evidence](notebooks/CFED-07-Ab2-Ab3.ipynb) | Ab2 and Ab3 training records | Six fits varying pooling or temperature |
| [08 Efficiency](notebooks/CFED-08-Efficiency.ipynb) | Original CPU and GPU measurements | Benchmark the original weights |
| [09 Official test](notebooks/CFED-09-Official-Test.ipynb) | Paired bootstrap, recall and confusion counts | Read-only replay of the completed evaluation |

To replicate training in Colab, select a CUDA runtime and set `TRAIN = True` in the relevant notebook. Place the extracted development images in `MyDrive/DUG-CPF/data`. All replication files go to `MyDrive/DUG-CPF/results/cfed/replications/<RUN_ID>`. For a local run set `IMAGE_DIR` explicitly. Set `SEEDS` to a list for a subset or leave it as `None` for all scheduled seeds.

For a full replication, train notebook 02 first, then use its run ID and `USE_NEW_TEACHERS = True` in notebooks 04–07. Without this setting the trainer uses the original archived exports. Reuse a run ID only for the same setup and one writer at a time. The pilot is independent. Notebook 09 always reads the archived official scores, regardless of new training runs. See the [evaluation record](experiments/cfed/evaluation.md).

## 6. Packaging

The first command exports the review package with a file manifest. The second exports the LNCS source for Overleaf. Both require a new output filename.

```bash
python scripts/package_cfed.py --output runs/CFED-review.zip
python scripts/package_cfed.py --paper-only --output runs/CFED-LNCS-source.zip
```
