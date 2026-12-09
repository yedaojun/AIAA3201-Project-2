"""DINOv2 patch-feature upsampling before nearest-normal retrieval.

The existing Part 3 AnyUp experiment upsamples *scores after retrieval*.
This experiment upsamples both reference and query features before matching.
The original Part 2 run is never modified.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

from anomaly_dino.official import load_model, post_eval, utils
from experiment_utils.common import DATA, MANIFEST, ROOT, configure, sha256, write_json
from part3.multilayer import read_rows, save_csv
from part3.upsampling import CHECKPOINT_SHA256, load_upsampler


OUTPUT = ROOT / 'results/part3_rebuild/feature_upsample'
MODES = ('bilinear', 'anyup', 'tiles', 'tiles_global', 'full896')
GUIDANCE_EDGE = 896
SCALE = 2


class FeatureExtractor:
    def __init__(self, model, mode, upsampler=None, *, cache_queries=True):
        self.model = model
        self.mode = mode
        self.upsampler = upsampler
        self.query_cache = {}
        self.cache_queries = cache_queries
        self.guidance_transform = transforms.Compose([
            transforms.Resize(GUIDANCE_EDGE, interpolation=transforms.InterpolationMode.BICUBIC,
                              antialias=True),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    @torch.inference_mode()
    def extract(self, source):
        key = str(source) if isinstance(source, (str, Path)) else None
        if key is not None and key in self.query_cache:
            vectors, mask, target, self.last_feature_ms = self.query_cache[key]
            return vectors.cuda(), mask, target
        if key is not None:
            torch.cuda.synchronize()
            started_feature = perf_counter()
        if isinstance(source, (str, Path)):
            with Image.open(source) as opened:
                original = opened.convert('RGB')
        else:
            original = Image.fromarray(source)
        coarse_image, coarse_grid = self.model.prepare_image(source if isinstance(source, str) else np.asarray(original))
        coarse = self.model.extract_features(coarse_image).astype(np.float32, copy=False)
        h, w = coarse_grid
        if coarse.shape[0] != h * w:
            raise ValueError('Official patch count does not match grid')
        target = (h * SCALE, w * SCALE)
        coarse_tensor = torch.from_numpy(coarse.T.copy()).reshape(1, -1, h, w).cuda()
        if self.mode == 'full896':
            # A second frozen-DINO pass on the original RGB at twice the
            # short edge keeps whole-image context and obtains new patches.
            high_image = self.guidance_transform(original)
            high_image = high_image[:, :high_image.shape[1] // 14 * 14,
                                    :high_image.shape[2] // 14 * 14]
            high = self.model.extract_features(high_image).astype(np.float32)
            hh, hw = high_image.shape[1] // 14, high_image.shape[2] // 14
            lifted = torch.from_numpy(high.T.copy()).reshape(1, -1, hh, hw).cuda()
            if (hh, hw) != target:
                lifted = F.interpolate(lifted, size=target, mode='bilinear', align_corners=False)
        elif self.mode in ('tiles', 'tiles_global'):
            # Each half-size crop is independently resized to 448 short edge.
            # Unlike feature interpolation, this exposes native image detail
            # to DINO before the patch descriptors are computed.
            width, height = original.size
            xmid, ymid = width // 2, height // 2
            bounds = ((0, 0, xmid, ymid), (xmid, 0, width, ymid),
                      (0, ymid, xmid, height), (xmid, ymid, width, height))
            tiles = []
            for box in bounds:
                crop = np.asarray(original.crop(box))
                tile_image, tile_grid = self.model.prepare_image(crop)
                tile_features = self.model.extract_features(tile_image).astype(np.float32)
                th, tw = tile_grid
                tile = torch.from_numpy(tile_features.T.copy()).reshape(1, -1, th, tw).cuda()
                if (th, tw) != (h, w):
                    tile = F.interpolate(tile, size=(h, w), mode='bilinear', align_corners=False)
                tiles.append(tile)
            lifted = torch.cat((torch.cat(tiles[:2], dim=3),
                                torch.cat(tiles[2:], dim=3)), dim=2)
            if self.mode == 'tiles_global':
                global_context = F.interpolate(coarse_tensor, size=target, mode='bilinear',
                                               align_corners=False)
                lifted = 0.5 * F.normalize(lifted, p=2, dim=1) + \
                         0.5 * F.normalize(global_context, p=2, dim=1)
        elif self.mode == 'anyup':
            guidance = self.guidance_transform(original).unsqueeze(0).cuda()
            lifted = self.upsampler(guidance, coarse_tensor, output_size=target,
                                    q_chunk_size=128)
        else:
            lifted = F.interpolate(coarse_tensor, size=target, mode='bilinear',
                                   align_corners=False)
        vectors = lifted.squeeze(0).permute(1, 2, 0).reshape(-1, coarse.shape[1]).contiguous()
        if not torch.isfinite(vectors).all():
            raise ValueError('Nonfinite upsampled features')
        coarse_mask = self.model.compute_background_mask(coarse, coarse_grid,
                                                         threshold=10, masking_type=True)
        # Preserve the official PCA foreground rule. The only changed variable is
        # feature resolution before matching.
        mask = np.repeat(np.repeat(coarse_mask.reshape(h, w), SCALE, axis=0), SCALE, axis=1)
        vectors = F.normalize(vectors, p=2, dim=1)
        mask = mask.reshape(-1)
        if key is not None:
            torch.cuda.synchronize()
            self.last_feature_ms = 1000 * (perf_counter() - started_feature)
            if self.cache_queries:
                self.query_cache[key] = (vectors.cpu(), mask, target, self.last_feature_ms)
        return vectors, mask, target


class Detector:
    def __init__(self, extractor, references, reference_cache=None):
        self.extractor = extractor
        reference_cache = reference_cache if reference_cache is not None else {}
        bank = []
        for path in references:
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(path)
            for index, rotated in enumerate(utils.augment_image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))):
                key = (str(path), index)
                if key not in reference_cache:
                    features, _, _ = extractor.extract(rotated)
                    reference_cache[key] = features.cpu()
                else:
                    features = reference_cache[key].cuda()
                # Official Part 2 keeps every reference patch, including background.
                bank.append(features)
        self.bank = torch.cat(bank).contiguous()
        self.bank_t = self.bank.T.contiguous()

    @torch.inference_mode()
    def predict(self, path, *, save_map=False):
        features, mask, grid = self.extractor.extract(str(path))
        torch.cuda.synchronize()
        started = perf_counter()
        mask_device = torch.from_numpy(mask).cuda()
        foreground = features[mask_device]
        parts = []
        for chunk in foreground.split(128):
            parts.append(1.0 - (chunk @ self.bank_t).max(dim=1).values)
        distances = torch.cat(parts)
        patch = torch.zeros(len(mask), device='cuda', dtype=torch.float32)
        patch[mask_device] = distances.clamp_min_(0)
        scores = patch.cpu().numpy().astype(np.float64)
        score = float(post_eval.mean_top1p(scores))
        torch.cuda.synchronize()
        elapsed_ms = self.extractor.last_feature_ms + 1000 * (perf_counter() - started)
        return score, scores.reshape(grid) if save_map else None, elapsed_ms
