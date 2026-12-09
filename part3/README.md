# Part 3: Multi-Scale Retrieval, Guided Upsampling & Controlled Ablation

All Part 3 methods from the final paper are consolidated under `part3/`:

| Paper Method / Section | Entry Point | Description |
| --- | --- | --- |
| **Part 3 Final — Multi-Context + Dual AnyUp (Sec. 3.5)** | `part3/final_multicontext_anyup.py` | Single-image CLI detector (`448/672` global scales + 4-quadrant local tiles + zero-shot dual AnyUp `2x` score-map upsampling). |
| **Part 3 Final — Interactive GUI Demo** | `part3/demo_final_multicontext_anyup.py` | Interactive product inspector calling the same `FinalDetector` as the CLI. |
| **Part 3 Controlled Ablation — Two-layer A (Sec. 3.4)** | `part3/two_layer_ablation.py` (core: `part3/multilayer.py`) | Pre-fixed 448-px frozen descriptor ablation concatenating transformer blocks 8 and 11 (768-D). |
| **Zero-Shot AnyUp Score-Map Upsampling (Sec. 3.5)** | `part3/upsampling.py` | Pretrained AnyUp value-tensor replacement (`V <- D_448, D_672`). |
| **Local 4-Quadrant Tile Features (Sec. 3.5)** | `part3/local_features.py` | Non-overlapping 4-quadrant tile extraction fused with global 448-px context. |

## Quick Commands

```powershell
# Part 3 Final single-image CLI (Sec. 3.5)
python -m part3.final_multicontext_anyup --category capsules --shots 4 --seed 0 --image data/VisA_pytorch/1cls/capsules/test/good/427.JPG --output results/final_demo/427

# Part 3 Final interactive GUI demo
python -m part3.demo_final_multicontext_anyup

# Part 3 Two-layer A controlled ablation (Sec. 3.4)
python -m part3.two_layer_ablation --shots 4 --seeds 0 1 2
```

See the [root README](../README.md) for environment setup, VisA dataset preparation, and AnyUp checkpoint download.