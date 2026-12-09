"""Build a fresh local Project 2 submission from explicit release files."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRS = ("Part1", "Part2", "anomaly_baseline", "anomaly_dino", "configs",
               "experiment_utils", "part3", "tests", "experiments/part3_review_2026_12_08")
SOURCE_SUFFIXES = {".py", ".md", ".json", ".txt"}
PART3 = ("__init__.py", "multilayer.py", "multiscale_fusion.py", "high_resolution_pilot.py",
         "pixel_ap.py", "upsampling.py", "anyup_ap_seeds.py", "multiscale_full_pixel.py",
         "multiscale_pixel.py", "multiscale_pixel_seeds.py")
REBUILD = ("__init__.py", "anyup_672_maps.py", "feature_upsample.py", "tri_context_fusion.py",
           "tri_context_pixel.py")
REPORT = (
    "main.pdf", "main.tex", "final_method.tex", "final_results.tex", "references.bib", "cvpr.sty",
    "ieeenat_fullname.bst", "README.md", "benchmark_final.py", "final_assets.py",
    "figures/review_template.pdf", "figures/final_shot_curves.pdf", "figures/submission_cases.pdf",
    "tables/review_category_rows.tex", "tables/final_numbers.tex", "tables/final_heldout_rows.tex",
    "tables/final_efficiency_rows.tex", "evidence/final_qualitative_cases.json",
    "evidence/final_development_endpoints.csv", "evidence/stage3_heldout_by_category.csv",
    "evidence/stage3_heldout_summary.json", "evidence/stage4_cascade_operating_points.csv",
    "evidence/shot_curve_baselines_and_final.csv", "evidence/shot_curve_two_layer_a.csv",
)
RESULTS = ("part1", "part2", "part1_autoencoder_multiseed", "part2_anomalyclip_multiseed",
           "part3/multilayer", "part3/high_resolution_pilot", "part3/multiscale_fusion",
           "part3_rebuild/feature_upsample/tiles_global", "part3_rebuild/tri_context_fusion",
           "part3_rebuild/tri_context_pixel")
TOOLS = (
    "setup_third_party.py", "download_clip_weights.py", "audit_part2.py", "build_part1_supplement.py",
    "build_part2_report.py", "benchmark_part1_part2.py", "compare_prediction_logs.py",
    "draw_part1_pipeline.py", "draw_part2_pipeline.py", "build_extensions_report.py", "audit_extensions.py",
    "export_prediction_logs.py", "run_optional_multiseed.py", "audit_optional_multiseed.py",
    "write_optional_multiseed_report.py", "record_submission_demo.py", "record_tk_demo_window.py",
    "package_submission_demo.py", "assemble_final_submission.py", "check_final_submission.py",
)
DOCS = ("experiment_logging.md", "optional_extensions.md", "optional_multiseed.md",
        "part1_part2_requirements_and_analysis.md", "part2_method.md", "RESULTS.md", "WORKFLOW.md")


def copy(src, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, destination)


def tree(source, destination, suffixes):
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if (path.is_file() and path.suffix in suffixes
                and all(not part.startswith(".") and part != "__pycache__" for part in relative.parts)):
            copy(path, destination / relative)


def manifest(destination):
    files = []
    for path in sorted(destination.rglob("*")):
        if path.is_file() and path.name != "BUNDLE_MANIFEST.json":
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            files.append({"path": path.relative_to(destination).as_posix(), "bytes": path.stat().st_size,
                          "sha256": digest})
    return {"file_count": len(files), "total_bytes": sum(row["bytes"] for row in files), "files": files}


def write_archive(path, root, files):
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w", ZIP_DEFLATED) as package:
        for name in files:
            package.write(root / name, name)
    with ZipFile(path) as package:
        if package.testzip():
            raise ValueError(f"Invalid archive: {path}")


def copy_heldout_records(destination):
    archived = ROOT / "results/part3_review_2026_12_08/stage3/frozen_4shot"
    records = []
    for source in sorted(archived.glob("*/seed_*/predictions.csv")):
        folder = destination / "results/heldout_visa_4shot" / source.parent.relative_to(archived)
        with source.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            if row["arm"].startswith("final_"):
                row["arm"] = "full_final"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for name in ("calibration.csv", "thresholds.json"):
            copy(source.with_name(name), folder / name)
        records.extend(rows)
    if len(records) != 7212 or len({(r["category"], r["seed"], r["file"], r["arm"]) for r in records}) != 7212:
        raise ValueError("Held-out records differ from the 7,212 frozen predictions")


def assemble(destination, demo, archive_dir):
    destination.mkdir(parents=True, exist_ok=False)
    for name in ("README.md", ".gitignore", ".gitattributes", "THIRD_PARTY_NOTICES.md",
                 "run_part1.py", "run_part2.py", *[p.name for p in ROOT.glob("requirements*.txt")]):
        copy(ROOT / name, destination / name)
    for name in SOURCE_DIRS:
        tree(ROOT / name, destination / name, SOURCE_SUFFIXES)
    for directory, entries in (("part3", PART3), ("part3_rebuild", REBUILD),
                               ("tools", TOOLS), ("report", REPORT)):
        for name in entries:
            copy(ROOT / directory / name, destination / directory / name)
    for name in DOCS:
        copy(ROOT / "docs" / name, destination / "docs" / name)
    tree(ROOT / "docs/published_results", destination / "docs/published_results", {".md", ".json", ".csv"})
    for path in sorted((ROOT / "docs/figures").iterdir()):
        if path.name.startswith(("part1_", "part2_", "published_")):
            copy(path, destination / "docs/figures" / path.name)
    tree(ROOT / "report/evidence/final_benchmark", destination / "report/evidence/final_benchmark",
         {".json", ".csv", ".png"})
    public_files = [path.relative_to(destination).as_posix() for path in sorted(destination.rglob("*"))
                    if path.is_file()]
    write_archive(archive_dir / "AIAA3201_Project2_GitHub_Source.zip", destination, public_files)
    writable = {".tex", ".pdf", ".bib", ".sty", ".bst"}
    report_files = [p.removeprefix("report/") for p in public_files if p.startswith("report/") and
                    (Path(p).suffix in writable or p == "report/README.md")]
    write_archive(archive_dir / "AIAA3201_Project2_Report_LaTeX.zip", destination / "report", report_files)

    for name in RESULTS:
        tree(ROOT / "results" / name, destination / "results" / name, {".json", ".csv"})
    copy_heldout_records(destination)
    for name in ("part1", "part2"):
        path = destination / "results" / name / "csv_export_metadata.json"
        if path.is_file():
            metadata = json.loads(path.read_text(encoding="utf-8"))
            metadata["path_base"] = "project root"
            path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    copy(demo, destination / "anomaly_demo.zip")
    (destination / "提交清单.md").write_text(
        "# AIAA 3201 Project 2 本地交稿清单\n\n"
        "- Canvas 论文使用 report/main.pdf。\n"
        "- Canvas 交互演示使用 anomaly_demo.zip。\n"
        "- 公开代码候选见单独的 GitHub Source ZIP。\n"
        "- results 按方法保存逐图分数、阈值和统计。原图、模型权重和完整分数图按复现说明准备。\n",
        encoding="utf-8")
    inventory = manifest(destination)
    (destination / "BUNDLE_MANIFEST.json").write_text(
        json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{inventory['file_count']} files, {inventory['total_bytes'] / 2**20:.2f} MiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--archives", type=Path, default=ROOT / "output/submission")
    args = parser.parse_args()
    assemble(args.output, args.demo, args.archives)


if __name__ == "__main__":
    main()
