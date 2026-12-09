# Final detector experiments

The released detector is defined by final_detector.py, branches.py,
inference.py and the relative reference filenames and thresholds in
configs/final_detector.json. The project README documents data and checkpoint
setup, the CLI, and the interactive demo.

- Open the GUI with python -m part3.demo_final_multicontext_anyup.
- See the groupwise decisions and labels in the final submission's results.
- Use report/evidence/final_benchmark for the 120-image comparison at four shots.
- The held-out and cascade summaries are under report/evidence.

The six held-out categories use VisA's official split. Their normal reference
and calibration subsets are selected before the held-out queries are scored.
Pixel annotations are consumed during evaluation.

Run the following from the project root with the required data and weights in
place. The held-out evaluation expects the official archive as VisA_20220922.zip.

    python -m report.benchmark_final --output results/final_benchmark_rerun
    python -m experiments.part3_review_2026_12_08.prepare_unseen
    python -m experiments.part3_review_2026_12_08.stage3
    python -m experiments.part3_review_2026_12_08.stage3_report

The cascade analysis reuses the development-set official maps and intermediate
AnyUp grids from the original experiments, along with the held-out evaluation
outputs. Its saved operating points are distributed in the report evidence.
