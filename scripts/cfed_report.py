"""Build LNCS tables and plots from the CPU replay, including the matched-seed ablations."""
import csv
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from cfed_targets import CLASSES, ROOT, STUDY, receipts


def table(paper, key, caption, columns, rows, fmt, label=None):
    items = [r"\begin{table}[tb]", r"\centering", r"\caption{" + caption + "}"]
    label = label or "tab:cfed-" + key.replace("_", "-")
    items.append(r"\label{" + label + "}")
    items += [r"\begingroup", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{" + fmt + "}",
              r"\toprule", " & ".join(columns) + r" \\", r"\midrule"]
    items.extend(" & ".join(row) + r" \\" for row in rows)
    items += [r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\end{table}"]
    (paper / "tables" / f"cfed_{key}.tex").write_text("\n".join(items) + "\n")


def mean_sd(values):
    result = f"{100*values.mean():.2f}"
    if len(values) > 1:
        result += rf" $\pm$ {100*values.std(ddof=1):.2f}"
    return result


def results_tables(paper, scores, intervals):
    overall = scores[scores.subset == "overall"]
    primary = ["B0", "B1", "B1-long", "B2", "A-in", "M", "C1", "CM", "E"]
    rows = []
    for arm in primary:
        g = overall[overall.arm == arm]
        rows.append([arm, str(len(g)), mean_sd(g.balanced_accuracy), mean_sd(g.macro_F1),
                     mean_sd(g.macro_OVR_AUROC)])
    table(paper, "test_main", "Official test results in percent. Means and sample SDs describe "
          "training seeds. E is a single ensemble.", ["Arm", "Fits", "BA", "Macro-F1",
          "Macro AUROC"], rows, "lrrrr")
    rows = []
    for row in intervals[intervals.quantity == "BA_pp"].itertuples():
        rows.append([row.contrast.replace("-", " $-$ ", 1), f"{row.estimate:+.2f}",
                     f"[{row.low:+.2f}, {row.high:+.2f}]"])
    table(paper, "contrasts", "Paired differences in test balanced accuracy (pp). Intervals use "
          "10,000 class-stratified lesion-bootstrap draws conditional on the fitted models.",
          ["Contrast", "Difference", r"95\% interval"], rows, "lrr")
    matched = overall[overall.seed.isin([0, 1, 2])]
    reference = matched.loc[matched.arm == "M", "balanced_accuracy"].mean()
    rows = []
    for arm in ["B1", "B1-long", "M", "Ab1-l09", "Ab1-l10", "Ab2", "Ab3"]:
        g = matched[matched.arm == arm]
        rows.append([arm, mean_sd(g.balanced_accuracy), f"{100*g.macro_F1.mean():.2f}",
                     f"{100*(g.balanced_accuracy.mean()-reference):+.2f}" if arm != "M" else "--"])
    table(paper, "ablation", "Schedule and target ablations on seeds 0--2. Differences use M on the same seeds.",
          ["Arm", r"BA (\%)", r"Macro-F1 (\%)", r"$\Delta$BA vs.\ M (pp)"], rows, "lrrr")
    rows = []
    for subset, label in [("overall", "Overall"), ("histopathology", "Histopathology"),
                          ("unseen_source", "Unseen source")]:
        for arm in ["B1", "M"]:
            g = scores[(scores.arm == arm) & (scores.subset == subset)]
            rows.append([label, str(g.images.iloc[0]), arm, f"{100*g.balanced_accuracy.mean():.2f}",
                         f"{100*g.tail_recall.mean():.2f}", f"{100*g.malignant_recall.mean():.2f}",
                         f"{g.malignant_AUROC.mean():.3f}"])
    table(paper, "subsets", "Prespecified subsets. BA and recall are seed means in percent. "
          "The malignant group comprises MEL, BCC and AKIEC.", ["Subset", "Images", "Arm", "BA",
          "Tail recall", "Malig. recall", "Malig. AUC"], rows, "lrlrrrr")
    rows = []
    for arm in ["B0", "B1", "M", "A-in", "B2", "C1", "CM"]:
        g = overall[overall.arm == arm].sort_values("seed")
        rows.append([arm, *[f"{100*x:.2f}" for x in g.balanced_accuracy], mean_sd(g.balanced_accuracy)])
    table(paper, "seeds", "Balanced accuracy by seed on the official test set (percent).",
          ["Arm", "0", "1", "2", "3", "4", "Mean $\\pm$ SD"], rows, "lrrrrrr")
    rows = []
    for arm in ["B0", "B1", "B1-long", "C1", "B2", "A-in", "M", "CM", "E"]:
        g = overall[overall.arm == arm]
        values = [g.balanced_NLL, g.ECE_15, g.balanced_NLL_Tstar, g.ECE_15_Tstar]
        rows.append([arm, *["--" if v.isna().all() else f"{v.mean():.4f}" for v in values]])
    table(paper, "calibration", "Calibration metrics averaged over seeds. The shared development "
          "temperature is applied to the indicated one-hot models. Lower is better.",
          ["Arm", "Bal. NLL", "ECE", r"Bal. NLL ($T^*$)", r"ECE ($T^*$)"], rows, "lrrrr")


def settings_table(paper):
    groups = {}
    for record in receipts().values():
        rec = record["recipe"]
        key = (rec["backbone"], rec["batch"], rec["learning_rate"], rec["epochs"], rec["precision"])
        groups[key] = groups.get(key, 0) + 1
    names = {"convnext_tiny.in12k_ft_in1k": "ConvNeXt-Tiny",
             "mobilenetv3_large_100.ra_in1k": "MobileNetV3-Large"}
    rows = [[names[arch], str(n), str(batch), str(lr), str(epochs), dtype.removeprefix("torch.")]
            for (arch, batch, lr, epochs, dtype), n in sorted(groups.items())]
    table(paper, "settings", "Training settings from the 60 completed runs. The first row includes "
          "ten teachers. Only B1-long uses the extended schedule.",
          ["Architecture", "Fits", "Batch", "Peak LR", "Epochs", "Autocast"], rows, "lrrrrl")


def development_assets(paper, dev, posteriors):
    ref = pd.read_csv(STUDY / "development-report/diagnostic_reference.csv")
    merged = dev.merge(ref, on="image_id", validate="one_to_one")
    if len(merged) != len(dev) or len(ref) != len(dev):
        raise ValueError("Missing or unexpected diagnostic reference IDs")
    counts = merged.groupby("dx").agg(images=("image_id", "size"), lesions=("lesion_id", "nunique"))
    kinds = pd.crosstab(merged.dx, merged.dx_type)[["histo", "follow_up", "consensus", "confocal"]]
    data = counts.join(kinds).reindex(CLASSES)
    data.loc["Total"] = data.sum()
    data = data.rename_axis("diagnosis").reset_index()
    archived_data = pd.read_csv(STUDY / "development-report/table1_ham_development.csv")
    pd.testing.assert_frame_equal(data, archived_data, check_dtype=False)
    rows = [[str(row[0]).upper() if row[0] != "Total" else "Total",
             *[f"{n:,}" for n in row[1:]]] for row in data.itertuples(index=False, name=None)]
    table(paper, "ham_development", "HAM10000 development cohort by diagnosis. The final four "
          "columns count images by diagnostic reference standard.", ["Class", "Images", "Lesions",
          "Histology", "Follow-up", "Consensus", "Confocal"], rows, "lrrrrrr", "tab:cfed-ham-development")
    archived = pd.read_csv(STUDY / "development-report/D1_by_class.csv")
    fig, ax = plt.subplots(figsize=(5.7, 2.65))
    for arm, label, offset, marker in [("M", "Held-out", -0.08, "o"), ("A-in", "In-sample", 0.08, "s")]:
        true_p = posteriors[arm][np.arange(len(dev)), dev.label]
        means = pd.Series(true_p).groupby(dev.dx).mean().reindex(CLASSES)
        old = archived[archived.target == label].set_index("dx").loc[CLASSES]
        np.testing.assert_allclose(means, old.mean_p_true, atol=1e-7)
        prob = posteriors[arm]
        entropy = -np.sum(prob * np.log(np.maximum(prob, 1e-300)), axis=1)
        matches = prob.argmax(axis=1) == dev.label.to_numpy()
        for values, column in [(entropy, "mean_entropy_nats"), (matches, "argmax_agreement")]:
            mean = pd.Series(values).groupby(dev.dx).mean().reindex(CLASSES)
            np.testing.assert_allclose(mean, old[column], atol=1e-7)
        ax.scatter(np.arange(7) + offset, means, marker=marker, label=label)
    ax.set_xticks(range(7), CLASSES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean reference probability")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(paper / "figures/figure_2_D1.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def recall_plot(paper, intervals):
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    recall = intervals[intervals.quantity == "recall_pp"]
    for i, row in enumerate(recall.itertuples()):
        m = row.estimate
        ax.errorbar(m, i, xerr=[[m-row.low], [row.high-m]], fmt="o", capsize=3,
                    color="#145e76" if m > 0 else "#963b29")
    ax.axvline(0, color="0.45", linewidth=1)
    ax.set_yticks(range(len(recall)), recall.contrast.str.split("/").str[-1])
    ax.invert_yaxis()
    ax.set_xlabel("Recall difference, M minus B1 (percentage points)")
    fig.tight_layout()
    fig.savefig(paper / "figures/cfed_recall.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def efficiency(paper, scores):
    def read(device):
        with (STUDY / 'efficiency' / f'{device}.csv').open() as f:
            return {r['arm']: r for r in csv.DictReader(f)}

    cpu, gpu = read('cpu'), read('gpu')
    arms = ['B1', 'M', 'C1', 'CM', 'E']
    if set(cpu) != set(gpu) or set(gpu) != set(arms):
        raise ValueError("Efficiency records are incomplete")

    def latency(r):
        q1, m, q3 = [float(r[c]) for c in ['q1_ms', 'median_ms', 'q3_ms']]
        if not q1 <= m <= q3:
            raise ValueError("Invalid latency quartiles")
        return f'{m:.2f} [{q1:.2f}, {q3:.2f}]'

    table = [r'''\begin{table}[tb]
    \centering
    \caption{Single-image latency in ms as median [first quartile, third quartile] and throughput in images/s at batch 64. The lower panel reports model size, convolution and linear FLOPs, and peak allocated GPU memory in MiB.}
    \label{tab:cfed-efficiency}
    \begingroup
    \setlength{\tabcolsep}{3pt}
    \begin{tabular}{lrrrr}
    \toprule
    & \multicolumn{2}{c}{Latency (ms)} & \multicolumn{2}{c}{Images/s} \\
    \cmidrule(lr){2-3}\cmidrule(lr){4-5}
    Arm & Xeon & L4 & Xeon & L4 \\
    \midrule''']
    for a in arms:
        x, y = cpu[a], gpu[a]
        if any(x[c] != y[c] for c in ('parameters', 'conv_linear_flops')):
            raise ValueError(f'Architecture mismatch for {a}')
        table.append(' & '.join([a,latency(x),latency(y),f"{float(x['images_per_second']):.2f}",f"{float(y['images_per_second']):.1f}"])+r' \\')
    table.append(r'''\bottomrule
    \end{tabular}
    \par\medskip
    \begin{tabular}{lrrrr}
    \toprule
    Arm & Params (M) & GFLOPs & Peak (batch 1) & Peak (batch 64) \\
    \midrule''')
    for a in arms:
        g = gpu[a]
        table.append(' & '.join([a,f"{int(g['parameters'])/1e6:.2f}",f"{int(g['conv_linear_flops'])/1e9:.2f}",*[f"{int(g['peak_allocated_bytes_batch'+b])/2**20:.1f}" for b in ('1','64')]])+r' \\')
    table.append(r'''\bottomrule
    \end{tabular}
    \endgroup
    \end{table}''')
    (paper / 'tables/cfed_efficiency.tex').write_text('\n'.join(table)+'\n')
    ba = scores[scores.subset == "overall"].groupby("arm").balanced_accuracy.mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(6.1, 3.05), sharey=True)
    panels = [(axes[0], cpu, 'Intel Xeon', [20, 50, 100, 300, 700], (11, 1050)),
              (axes[1], gpu, 'NVIDIA L4', [5, 10, 20, 40, 60], (3.6, 90))]
    for ax, d, title, ticks, xlim in panels:
        ax.set_xscale('log')
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks,[str(t) for t in ticks])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(axis='y',color='0.90',linewidth=0.6)
        ax.set_title(title,fontsize=11)
        ax.spines[['top','right']].set_visible(False)
        for a in arms:
            q1, m, q3 = [float(d[a][c]) for c in ('q1_ms','median_ms','q3_ms')]
            color = '#a84a1b' if a in ('M','CM') else '#175774'
            ax.errorbar(m,ba[a],xerr=[[m-q1],[q3-m]],fmt='o',markersize=5,capsize=2,color=color)
            off = {'CM':(4,6),'B1':(0,-14),'M':(-4,7),'C1':(5,3),'E':(-9,7)}[a]
            ax.annotate(a,(m,ba[a]),xytext=off,textcoords='offset points',color=color)
    axes[0].set_ylim(72,81)
    axes[0].set_ylabel('Balanced accuracy (%)')
    fig.supxlabel('Median single-image latency (ms, log scale)',fontsize=10,y=.02)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(paper / 'figures/cfed_accuracy_cost.pdf', metadata={"CreationDate": None})
    plt.close(fig)


def render(out, dev, posteriors):
    paper = out / "paper"
    (paper / "figures").mkdir(parents=True)
    (paper / "tables").mkdir()
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    scores = pd.read_csv(out / "metrics_by_seed.csv")
    intervals = pd.read_csv(out / "paired_intervals.csv")
    settings_table(paper)
    development_assets(paper, dev, posteriors)
    results_tables(paper, scores, intervals)
    recall_plot(paper, intervals)
    efficiency(paper, scores)
    for item in ["cfed.tex", "references.bib", "figures/cfed_failure_cases.pdf"]:
        shutil.copyfile(ROOT / "paper" / item, paper / item)
