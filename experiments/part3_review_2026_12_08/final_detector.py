"""Frozen Part 3 inference for the final report and demo."""

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from experiment_utils.common import DATA, ROOT, write_json
from part3.records import read_json
from .branches import Branches
from .inference import configure_inference, fuse_scores, heatmap

LOCK = ROOT / "configs/final_detector.json"


def settings():
    return read_json(LOCK)["categories"]


class FinalDetector:
    def __init__(self, category, shots, seed, *, data_root=None):
        configure_inference()
        category_settings = settings()[category]
        config = category_settings["settings"][f"{shots}/{seed}"]
        self.category, self.shots, self.seed = category, shots, seed
        self.thresholds = tuple(config["thresholds"])
        self.references = config["references"]
        if len(self.references) != shots or len(self.thresholds) != 5 or min(self.thresholds) <= 0:
            raise ValueError("Invalid frozen detector setting")
        if data_root is None:
            data_root = DATA if category_settings["cohort"] == "original" else ROOT / "data/VisA_stage3_locked"
        paths = [Path(data_root) / category / "train/good" / name for name in self.references]
        self.branches = Branches(paths, seed, chunk_size=512, tile_batch_size=1)

    def predict(self, path, *, rng_seed=20261208):
        np.random.seed(rng_seed)
        torch.cuda.synchronize()
        started = perf_counter()
        scores = self.branches.score(path)
        global_score, score = fuse_scores(scores.low, scores.high, scores.local, self.thresholds)
        dense = heatmap(scores, self.thresholds)
        threshold = self.thresholds[4]
        decision = "NG" if score > threshold else "OK"
        torch.cuda.synchronize()
        elapsed = 1000 * (perf_counter() - started)
        return dict(category=self.category, shots=self.shots, seed=self.seed,
                    image=Path(path).name, reference_filenames=self.references,
                    score_448=scores.low, score_672=scores.high, score_local=scores.local,
                    global_score=global_score, image_score=score, image_threshold=threshold,
                    final_decision=decision, elapsed_ms=elapsed), dense


def panels(path, dense):
    with Image.open(path) as source:
        original = source.convert("RGB")
    scaled = np.rint(np.clip(dense / 1.5, 0, 1) * 255).astype(np.uint8)
    heat = Image.fromarray(cv2.cvtColor(cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB))
    return original, heat, Image.blend(original, heat, .45)


def save_prediction(folder, path, result, dense):
    write_json(folder / "prediction.json", result)
    np.save(folder / "anomaly_map.npy", dense)
    canvas = Image.new("RGB", (1260, 464), "#F2F6F7")
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), f"Final {result['final_decision']}   Score {result['image_score']:.5f}   "
                        f"Threshold {result['image_threshold']:.5f}", fill="#13394b")
    for i, (label, item) in enumerate(zip(("Input", "Anomaly heatmap", "Overlay"), panels(path, dense))):
        item.thumbnail((396, 390))
        canvas.paste(item, (420 * i + (420 - item.width) // 2, 56 + (390 - item.height) // 2))
        draw.text((420 * i + 14, 34), label, fill="#13394b")
    canvas.save(folder / "prediction.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", required=True, choices=tuple(settings()))
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--shots", type=int, choices=(1, 2, 4, 8), default=4)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    detector = FinalDetector(args.category, args.shots, args.seed, data_root=args.data_root)
    result, dense = detector.predict(args.image.resolve(strict=True))
    save_prediction(args.output, args.image, result, dense)
    print(f"Final {result['final_decision']}: score {result['image_score']:.6f}, "
          f"threshold {result['image_threshold']:.6f}")


if __name__ == "__main__":
    main()
