"""Edit the recorded Part 3 wait times and package the three live demos."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
import numpy as np

FPS = 15
SIZE = (1280, 720)


def writer(path):
    stream = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    if not stream.isOpened():
        raise RuntimeError(f"Unable to encode {path}")
    return stream


def caption(frame, text):
    base = np.full((SIZE[1], SIZE[0], 3), (57, 42, 27), dtype=np.uint8)
    scaled = cv2.resize(frame, (1176, 662), interpolation=cv2.INTER_AREA)
    base[:662, 52:1228] = scaled
    cv2.putText(base, text, (54, 697), cv2.FONT_HERSHEY_SIMPLEX, .85,
                (247, 246, 243), 2, cv2.LINE_AA)
    return base


def frames(path, spans, stream):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != FPS:
        raise ValueError(f"Unexpected recording format: {path}")
    try:
        for first, last, note in spans:
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            for _ in range(first, last):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Incomplete recording: {path}")
                stream.write(caption(frame, note) if note else frame)
    finally:
        capture.release()


def panel(title, subtitle):
    image = np.full((SIZE[1], SIZE[0], 3), (246, 244, 239), dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (1280, 15), (126, 117, 22), -1)
    cv2.putText(image, title, (72, 315), cv2.FONT_HERSHEY_SIMPLEX,
                1.7, (74, 56, 32), 3, cv2.LINE_AA)
    cv2.putText(image, subtitle, (75, 375), cv2.FONT_HERSHEY_SIMPLEX,
                .92, (80, 73, 62), 2, cv2.LINE_AA)
    return image


def package(p1, p2, raw, assets, output):
    output.mkdir(parents=True, exist_ok=True)
    log = json.loads(raw.with_suffix(".json").read_text(encoding="utf-8"))
    events = log["events"]
    results = [e["frame"] for e in events if e["event"] == "result"]
    closes = [e["frame"] for e in events if e["event"] == "picker_closed"]
    choices = [e["frame"] for e in events if e["event"] == "choose"]
    notes = ("427.JPG  |  Normal capsule image accepted",
             "034.JPG  |  Small capsule defect missed",
             "037.JPG  |  Capsule defect detected")
    bounds = (choices[1], choices[2], log["frames"])
    spans = []
    for i, (choice, closed, done, end) in enumerate(zip(choices, closes, results, bounds, strict=True)):
        spans.append((choice - 8 if i == 0 else choice, closed + 6, "Select a capsule image"))
        spans.append((done - 2, end, notes[i]))
    p3 = output / "part3.mp4"
    stream = writer(p3)
    try:
        frames(raw, spans, stream)
    finally:
        stream.release()
    combined = output / "anomaly_demo.mp4"
    stream = writer(combined)
    try:
        for image in [panel("AIAA 3201 Project 2", "Live product inspection across three methods")] * 40:
            stream.write(image)
        for title, detail, path in (
            ("Part 1   RGB template subtraction", "Inspect the input, score, decision and residual heatmap.", p1),
            ("Part 2   Official AnomalyDINO", "Compare a frozen DINOv2 patch against normal reference patches.", p2),
            ("Part 3   Final detector", "Use two global scales, local tiles and AnyUp score maps.", p3),
        ):
            for image in [panel(title, detail)] * 35:
                stream.write(image)
            capture = cv2.VideoCapture(str(path))
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            frames(path, [(0, count, "")], stream)
    finally:
        stream.release()
    documentation = (
        "# AIAA 3201 Project 2 interactive demo\n\n"
        "Open anomaly_demo.mp4 for all three parts or play an individual MP4.\n"
        "Each clip shows the actual image picker and model output. Part 3 uses "
        "capsules, four normal references, and group 0. Model-loading waits were edited.\n\n"
        "Part 3 accepts normal image 427.JPG, misses the small defect in 034.JPG, and detects "
        "the defect in 037.JPG. Each inference shows the image score, cutoff, OK/NG and pixel heatmap.\n\n"
        "The five representative_outputs folders compare Part 2 and Part 3 using a common "
        "display scale. Each folder includes the input, evaluation mask or all-zero normal mask, "
        "overlays, and score and decision metadata. See edit_manifest.json for the live Part 3 cases.\n"
    )
    with ZipFile(output / "anomaly_demo.zip", "w", ZIP_DEFLATED) as bundle:
        for path, name in ((p1, "part1.mp4"), (p2, "part2.mp4"), (p3, "part3.mp4"),
                           (combined, "anomaly_demo.mp4")):
            bundle.write(path, name, compress_type=ZIP_STORED)
        for path in sorted(assets.glob("*/*")):
            bundle.write(path, "representative_outputs/" + path.relative_to(assets).as_posix())
        bundle.writestr("README.md", documentation)
        bundle.writestr("edit_manifest.json", json.dumps({
            "part3_source": "Live Tk inference with the final detector",
            "part3_source_fps": FPS, "kept_frame_ranges": spans,
            "part3_predictions": log["predictions"],
        }, indent=2) + "\n")
    with ZipFile(output / "anomaly_demo.zip") as bundle:
        if bundle.testzip():
            raise ValueError("The ZIP failed its integrity check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("part1", "part2", "part3_raw", "assets", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    package(args.part1, args.part2, args.part3_raw, args.assets, args.output)


if __name__ == "__main__":
    main()
