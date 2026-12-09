"""Interactive file-picker demo for the final Part 3 inspector.

Run ``python -m part3.demo_final_multicontext_anyup`` from the project root.  The window calls
the same detector as the CLI. Only the selected product image is scored.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np
from PIL import ImageTk

from anomaly_baseline.demo import category_from_dataset_path
from experiment_utils.common import DATA, ROOT
from experiments.part3_review_2026_12_08.final_detector import FinalDetector, panels, settings

TITLE = "Part 3 - Final Anomaly Inspection"


class FinalDemo:
    def __init__(self) -> None:
        self.window = tk.Tk()
        self.window.title(TITLE)
        self.window.geometry("1160x680")
        self.window.minsize(1060, 600)
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None
        self.inspector = None
        self.inspector_key = None
        self.last_result = None
        self.error = None
        self.photos: list[ImageTk.PhotoImage] = []
        self.category = tk.StringVar(value="capsules")
        self.shots = tk.StringVar(value="4")
        self.seed = tk.StringVar(value="0")

        frame = ttk.Frame(self.window, padding=20)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="Part 3 · Final anomaly inspection",
                  font=("Segoe UI", 20, "bold")).pack(anchor="w")
        ttk.Label(frame, text="Multi-scale DINO retrieval with AnyUp heatmaps").pack(
            anchor="w", pady=(6, 18))
        controls = ttk.Frame(frame)
        controls.pack(fill="x")
        self.selectors = []
        for column, (name, variable, values) in enumerate((
            ("Category", self.category, tuple(settings())),
            ("References", self.shots, ("1", "2", "4", "8")),
            ("Reference group", self.seed, ("0", "1", "2")),
        )):
            ttk.Label(controls, text=name).grid(row=0, column=2 * column, padx=(0, 8))
            selector = ttk.Combobox(controls, textvariable=variable, values=values,
                                    state="readonly", width=14)
            selector.grid(row=0, column=2 * column + 1, padx=(0, 16))
            self.selectors.append(selector)
        self.choose_button = ttk.Button(controls, text="Choose image…", command=self.choose)
        self.choose_button.grid(row=0, column=6)
        self.status = ttk.Label(frame, text="Ready — choose an image", font=("Segoe UI", 14, "bold"))
        self.status.pack(anchor="w", pady=(20, 5))
        self.details = ttk.Label(frame, text="", wraplength=1100)
        self.details.pack(anchor="w")
        previews = ttk.Frame(frame)
        previews.pack(fill="both", expand=True, pady=16)
        self.image_labels = []
        for column, title in enumerate(("Input image", "Anomaly heatmap · fixed scale 0–1.5", "Overlay")):
            cell = ttk.Frame(previews)
            cell.grid(row=0, column=column, padx=8, sticky="nsew")
            previews.columnconfigure(column, weight=1)
            ttk.Label(cell, text=title).pack()
            image_label = ttk.Label(cell)
            image_label.pack(pady=8)
            self.image_labels.append(image_label)

    def choose(self) -> None:
        selected = self.select_image()
        if not selected:
            return
        inferred = category_from_dataset_path(selected, (ROOT / "data/VisA", DATA))
        if inferred in settings():
            self.category.set(inferred)
        self.run(Path(selected))

    def select_image(self, **options) -> str:
        return filedialog.askopenfilename(
            parent=self.window,
            title="Select product image",
            filetypes=[("Images", "*.JPG *.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")],
            **{"initialdir": DATA / self.category.get() / "test", **options},
        )

    def run(self, path: Path) -> None:
        if self.future is not None:
            return
        key = (self.category.get(), int(self.shots.get()), int(self.seed.get()))
        self.status.configure(text="Loading model / running live inference…", foreground="#334e68")
        self.last_result = self.error = None
        self.details.configure(text=path.name)
        for selector in self.selectors:
            selector.configure(state="disabled")
        self.choose_button.configure(state="disabled")
        self.future = self.executor.submit(self.infer, path, key)
        self.window.after(100, self.poll)

    def infer(self, path: Path, key: tuple[str, int, int]) -> tuple[dict, np.ndarray, Path]:
        if self.inspector_key != key:
            self.inspector = None
            self.inspector = FinalDetector(*key)
            self.inspector_key = key
        result, anomaly = self.inspector.predict(path)
        return result, anomaly, path

    def poll(self) -> None:
        if self.future is None:
            return
        if not self.future.done():
            self.window.after(100, self.poll)
            return
        try:
            result, anomaly, path = self.future.result()
            decision = result["final_decision"]
            self.status.configure(
                text=f"Final {decision}    Image score {result['image_score']:.4f}    Threshold {result['image_threshold']:.4f}",
                foreground="#a73232" if decision == "NG" else "#14785d",
            )
            self.details.configure(
                text=f"{result['category']}    {result['shots']} references    "
                     f"Group {result['seed']}    {path.name}"
            )
            self.photos.clear()
            for label, panel in zip(self.image_labels, panels(path, anomaly)):
                panel.thumbnail((340, 340))
                photo = ImageTk.PhotoImage(panel)
                self.photos.append(photo)
                label.configure(image=photo)
            self.last_result = result
        except Exception as error:
            self.error = error
            self.status.configure(text="Unable to inspect image", foreground="#a73232")
            self.details.configure(text=str(error))
        finally:
            self.future = None
            for selector in self.selectors:
                selector.configure(state="readonly")
            self.choose_button.configure(state="normal")

    def run_window(self) -> None:
        self.window.mainloop()
        self.executor.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    FinalDemo().run_window()


if __name__ == "__main__":
    main()
