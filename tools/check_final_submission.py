"""Verify the staged file inventory, required inputs, and demo archive."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from tools.assemble_final_submission import ROOT, manifest


def check(root):
    expected = json.loads((root / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
    if expected != manifest(root):
        raise ValueError("The staged file inventory or SHA-256 hashes differ")
    required = ("report/main.pdf", "report/main.tex", "report/final_method.tex",
                "report/final_results.tex", "report/figures/submission_cases.pdf",
                "report/evidence/final_benchmark/queries.csv", "configs/final_detector.json",
                "part3/final_multicontext_anyup.py", "part3/demo_final_multicontext_anyup.py", "run_part1.py", "run_part2.py")
    if any(not (root / name).is_file() for name in required):
        raise ValueError("The release is missing an expected file")
    if (root / "report/main.pdf").read_bytes()[:5] != b"%PDF-":
        raise ValueError("The report is not a PDF")
    with ZipFile(root / "anomaly_demo.zip") as demo:
        names = set(demo.namelist())
        needed = {"anomaly_demo.mp4", "part1.mp4", "part2.mp4", "part3.mp4",
                  "README.md", "edit_manifest.json"}
        if needed - names or demo.testzip():
            raise ValueError("The demo archive is missing content or fails CRC validation")
        cases = {n.split("/")[1] for n in names if n.startswith("representative_outputs/")}
        if len(cases) != 5:
            raise ValueError("Expected five matched representative examples")
    print(f"Verified {expected['file_count']} files and demo ZIP")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=ROOT / "Final Submission")
    check(parser.parse_args().root)


if __name__ == "__main__":
    main()
