# Attribution and data access

## Research data

The ISIC 2018 Task 3 [download page](https://challenge.isic-archive.com/data/#2018) lists the training images, challenge test images, ground truth, supplements and [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). The original HAM10000 release is on [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T). The project license covers the authors' software. Source data, image excerpts and pretrained weights retain their respective terms.

- HAM10000 Dataset © ViDIR Group, Department of Dermatology, Medical University of Vienna. P. Tschandl, C. Rosendahl and H. Kittler, [The HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161), Scientific Data 5, 180161 (2018).
- ISIC 2018. N. Codella et al., [Skin Lesion Analysis Toward Melanoma Detection 2018](https://arxiv.org/abs/1902.03368). The organizer credits the ViDIR Group and the anonymous MSK contribution for its aggregate 2018 training collection. CFED uses Task 3 only.
- `experiments/cfed/folds.csv` retains identifiers and diagnoses and adds two partitions. `official/test_manifest.csv` joins challenge labels to supplemental fields. `s4-source-audit/` describes how the subset was formed. Model outputs, confidence summaries and error rankings are derived results.
- The paper reproduces three labeled test images as an annotated comparison panel under the dataset terms. The cases are ISIC_0035842, ISIC_0034914 and ISIC_0035321. Full image archives are excluded.

## Code lineage

The repository developed from [duty00/dl-skin-lesion](https://github.com/duty00/dl-skin-lesion) under the [MIT license](LICENSE). The earlier implementation supplied the image transforms, class order and training utilities used to develop the CFED workflow. The original source remains available in the repository history.

- The stored `experiments/cfed/prelock/pilot/cfed_pilot.py` embeds the class order and transforms from the earlier `src/dataset.py` for standalone training. Its hash is recorded with the original fits.
- `scripts/train_cfed.py` consolidates the project’s Colab training routines. `scripts/cfed_targets.py` reconstructs the teacher pools and soft targets. `scripts/benchmark_cfed.py` adapts the original inference benchmark. The notebooks use these shared implementations and record results from the CPU review workflow.
- The original image exporter and evaluator remain in `scripts/05_export_official.py` and `scripts/06_eval_test.py`. The replay imports the evaluator’s metric functions.
- Distillation follows [Hinton et al.](https://arxiv.org/abs/1503.02531), the [statistical treatment of distillation](https://proceedings.mlr.press/v139/menon21a.html) and [Dao et al.](https://arxiv.org/abs/2104.09732). Logit adjustment follows [Menon et al.](https://arxiv.org/abs/2007.07314). The manuscript describes the lesion-level adaptation and comparisons.
- The manuscript uses the [Springer LNCS template](https://www.springer.com/gp/computer-science/lncs/conference-proceedings-guidelines). Obtain the template files from Springer. They are excluded from the review package.

## Dependencies

| Component | Role | License or terms |
| --- | --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) and [torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) | Tensor operations, model training, transforms | BSD-style terms and third-party notices |
| [timm](https://github.com/huggingface/pytorch-image-models/blob/main/LICENSE) | Model implementations | Apache-2.0 |
| [ConvNeXt-Tiny](https://huggingface.co/timm/convnext_tiny.in12k_ft_in1k) and [MobileNetV3-Large](https://huggingface.co/timm/mobilenetv3_large_100.ra_in1k) | Pretrained initialization | Apache-2.0 on the linked model cards |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) | Group splits and metrics | BSD-3-Clause |
| [NumPy](https://numpy.org/doc/stable/license.html), [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt), [pandas](https://github.com/pandas-dev/pandas/blob/main/LICENSE) | Arrays, calibration and tables | BSD-3-Clause and bundled notices |
| [Matplotlib](https://matplotlib.org/stable/project/license.html) | Scientific figures | Matplotlib license |
| [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | Image decoding | MIT-CMU |
| [pytest](https://github.com/pytest-dev/pytest/blob/main/LICENSE) | Tests | MIT |

AI assistance was used for planning, code, analysis and manuscript preparation. Model predictions were computed by the trained networks.
