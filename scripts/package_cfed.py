"""Package the CFED review files without a Git checkout, training images or model weights."""
import argparse
import hashlib
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [
    "README.md", "LICENSE", "THIRD_PARTY.md", "PROTOCOL.md", "requirements.txt", "requirements-cfed*.txt",
    "scripts/*cfed*.py", "scripts/05_export_official.py", "scripts/06_eval_test.py",
    "tests/test_cfed*.py", "notebooks/CFED-*.ipynb",
    "paper/cfed.tex", "paper/references.bib", "paper/tables/cfed_*.tex",
    "paper/figures/cfed_*.pdf", "paper/figures/figure_2_D1.pdf",
    "experiments/cfed/*.py", "experiments/cfed/*.md", "experiments/cfed/runs.jsonl",
    "experiments/cfed/folds*", "experiments/cfed/official/*.csv*",
    "experiments/cfed/official/completed.json", "experiments/cfed/development-report/*.csv",
    "experiments/cfed/efficiency/*.csv", "experiments/cfed/efficiency/*.json",
    "experiments/cfed/evidence/teacher_*.npz", "experiments/cfed/checks/*.json",
    "experiments/cfed/s4-source-audit/*.*", "experiments/cfed/prelock/**/*.*",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper-only", action="store_true", help="Make an LNCS source ZIP for Overleaf")
    args = parser.parse_args()
    entries = {}
    for pattern in PATTERNS:
        if args.paper_only and not pattern.startswith("paper/"):
            continue
        matches = [p for p in ROOT.glob(pattern) if p.is_file() and not p.is_symlink()
                   and p.resolve().is_relative_to(ROOT) and "__pycache__" not in p.parts
                   and not any(part.startswith(".") for part in p.relative_to(ROOT).parts)]
        if not matches:
            raise FileNotFoundError(pattern)
        for p in matches:
            name = p.relative_to(ROOT / "paper" if args.paper_only else ROOT).as_posix()
            if p.suffix not in {".csv", ".gz", ".tex", ".pdf", ".bib", ".ipynb", ".py",
                                ".json", ".jsonl", ".md", ".npz", ".txt"} and name != "LICENSE":
                raise ValueError(f"Unrecognized file: {name}")
            entries[name] = p.read_bytes()
    if not args.paper_only:
        entries["SHA256SUMS.txt"] = "".join(
            f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in sorted(entries.items())
        ).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x") as z:
        for name, data in sorted(entries.items()):
            z.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    print(f"{len(entries)} files | {args.output}")
    print("SHA-256", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
