"""Isolated Part 3 inference branches for the review experiments."""

from collections import defaultdict
from copy import copy
from dataclasses import dataclass
from pathlib import Path

import cv2
import faiss
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision import transforms

from anomaly_dino.official import load_model, post_eval, utils
from anomaly_dino.predict import OfficialPredictor
from part3.upsampling import load_upsampler
from part3.local_features import Detector, FeatureExtractor, SCALE


def high_resolution_view(model):
    """Keep separate preprocessing and share the same frozen DINO weights."""
    high = copy(model)
    high.smaller_edge_size = 672
    resize, *remaining = model.transform.transforms
    resize = copy(resize)
    resize.size = high.smaller_edge_size
    high.transform = transforms.Compose([resize, *remaining])
    return high


def restore_scores(upsampler, tensor, features, patch, shape, chunk_size):
    height, width = patch.shape
    guidance = torch.from_numpy(features.T.copy()).reshape(1, -1, height, width).cuda()
    values = torch.from_numpy(patch.astype(np.float32)).reshape(1, 1, height, width).cuda()
    target = (height * SCALE, width * SCALE)

    def replace_values(module, inputs):
        query, key, _ = inputs
        return query, key, values

    with upsampler.cross_decode.register_forward_pre_hook(replace_values):
        result = upsampler(tensor.unsqueeze(0).cuda(), guidance, output_size=target,
                           q_chunk_size=chunk_size)
    restored = result[0, 0].cpu().numpy()
    if restored.shape != target or not np.isfinite(restored).all():
        raise ValueError("Invalid learned score map")
    if restored.min() < patch.min() - 1e-6 or restored.max() > patch.max() + 1e-6:
        raise ValueError("Learned scores exceed the range of their patch values")
    return restored if shape is None else utils.dists2map(restored.astype(np.float64), shape)


def official_patch_scores(predictor, features, grid):
    mask = predictor.model.compute_background_mask(features, grid, threshold=10, masking_type=True)
    query = features[mask]
    faiss.normalize_L2(query)
    distances, _ = predictor.index.search(query, k=1)
    patch = np.zeros_like(mask, dtype=float)
    patch[mask] = (distances / 2).squeeze()
    return float(post_eval.mean_top1p(patch)), patch.reshape(grid)


def feature_grid(vectors, grid):
    return torch.from_numpy(vectors.T.copy()).reshape(1, -1, *grid).cuda()


def tile_vectors(model, image, tile_batch_size):
    width, height = image.size
    xmid, ymid = width // 2, height // 2
    bounds = ((0, 0, xmid, ymid), (xmid, 0, width, ymid),
              (0, ymid, xmid, height), (xmid, ymid, width, height))
    prepared = [model.prepare_image(np.asarray(image.crop(box))) for box in bounds]
    groups = defaultdict(list)
    for index, (tensor, _) in enumerate(prepared):
        groups[tuple(tensor.shape)].append(index)
    outputs = [None] * len(bounds)
    for indices in groups.values():
        for start in range(0, len(indices), tile_batch_size):
            batch_indices = indices[start:start + tile_batch_size]
            if len(batch_indices) == 1:
                index = batch_indices[0]
                outputs[index] = model.extract_features(prepared[index][0]).astype(np.float32)
                continue
            tensors = torch.stack([prepared[index][0] for index in batch_indices]).to(model.device)
            tokens = model.model.get_intermediate_layers(tensors)[0].cpu().numpy()
            for index, features in zip(batch_indices, tokens):
                outputs[index] = features.astype(np.float32, copy=False)
    return [(values, grid) for values, (_, grid) in zip(outputs, prepared)]


def local_patch_scores(detector, image, coarse, grid, tile_batch_size):
    model = detector.extractor.model
    height, width = grid
    target = (height * SCALE, width * SCALE)
    tiles = []
    for features, tile_grid in tile_vectors(model, image, tile_batch_size):
        tile = feature_grid(features, tile_grid)
        if tile_grid != grid:
            tile = F.interpolate(tile, size=grid, mode="bilinear", align_corners=False)
        tiles.append(tile)
    lifted = torch.cat((torch.cat(tiles[:2], dim=3), torch.cat(tiles[2:], dim=3)), dim=2)
    context = F.interpolate(feature_grid(coarse, grid), size=target, mode="bilinear",
                            align_corners=False)
    lifted = 0.5 * F.normalize(lifted, p=2, dim=1) + 0.5 * F.normalize(context, p=2, dim=1)
    vectors = lifted.squeeze(0).permute(1, 2, 0).reshape(-1, coarse.shape[1]).contiguous()
    if not torch.isfinite(vectors).all():
        raise ValueError("Nonfinite upsampled features")
    # Retain this PCA call and its original order. Its random state is part of
    # the existing foreground procedure, even when both branches share tokens.
    mask = model.compute_background_mask(coarse, grid, threshold=10, masking_type=True)
    mask = np.repeat(np.repeat(mask.reshape(grid), SCALE, axis=0), SCALE, axis=1).reshape(-1)
    vectors = F.normalize(vectors, p=2, dim=1)
    mask_device = torch.from_numpy(mask).cuda()
    chunks = vectors[mask_device].split(128)
    distances = torch.cat([1.0 - (chunk @ detector.bank_t).max(dim=1).values for chunk in chunks])
    patch = torch.zeros(len(mask), device="cuda", dtype=torch.float32)
    patch[mask_device] = distances.clamp_min_(0)
    scores = patch.cpu().numpy().astype(np.float64)
    return float(post_eval.mean_top1p(scores)), scores.reshape(target)


@dataclass
class BranchScores:
    low: float
    high: float
    local: float
    low_patch: np.ndarray
    high_patch: np.ndarray
    local_patch: np.ndarray
    low_map: np.ndarray | None
    high_map: np.ndarray | None


class Branches:
    def __init__(self, references, seed, *, chunk_size=512, tile_batch_size=1,
                 model=None, upsampler=None, reference_cache=None):
        self.chunk_size = chunk_size
        self.tile_batch_size = tile_batch_size
        self.low = model if model is not None else load_model()
        self.high = high_resolution_view(self.low)
        self.low_bank = OfficialPredictor(self.low, references, seed)
        self.high_bank = OfficialPredictor(self.high, references, seed)
        self.local_bank = Detector(FeatureExtractor(self.low, "tiles_global", cache_queries=False),
                                   references, reference_cache)
        # Query retrieval uses the contiguous transposed matrix exclusively.
        del self.local_bank.bank
        self.upsampler = upsampler if upsampler is not None else load_upsampler()

    @torch.inference_mode()
    def score(self, path: Path, *, restore=True, dense=True):
        # The old heatmap uses the decoded OpenCV size, including orientation
        # handling. Pillow reproduces the original backbone RGB input.
        shape = cv2.imread(str(path)).shape if restore and dense else None
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        pixels = np.asarray(image)
        tensor448, grid448 = self.low.prepare_image(pixels)
        features448 = self.low.extract_features(tensor448).astype(np.float32, copy=False)
        low, low_patch = official_patch_scores(self.low_bank, features448, grid448)
        low_map = (restore_scores(self.upsampler, tensor448, features448, low_patch, shape,
                                  self.chunk_size) if restore else None)

        tensor672, grid672 = self.high.prepare_image(pixels)
        features672 = self.high.extract_features(tensor672)
        high, high_patch = official_patch_scores(self.high_bank, features672, grid672)
        high_map = (restore_scores(self.upsampler, tensor672, features672, high_patch, shape,
                                   self.chunk_size) if restore else None)
        local, local_patch = local_patch_scores(self.local_bank, image, features448, grid448,
                                                self.tile_batch_size)
        return BranchScores(low, high, local, low_patch, high_patch, local_patch, low_map, high_map)
