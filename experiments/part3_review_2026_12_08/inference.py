"""Shared inference settings and branch fusion."""

import faiss
import torch
from threadpoolctl import threadpool_limits

from experiment_utils.common import ROOT, configure

OUTPUT = ROOT / "results/final_evaluation"


def configure_inference():
    configure()
    faiss.omp_set_num_threads(4)
    threadpool_limits(4)
    torch.backends.cuda.matmul.allow_tf32 = False


def fuse_scores(low_score, high_score, local_score, thresholds):
    low, high, global_threshold, local_threshold, _ = thresholds
    global_score = .5 * (low_score / low + high_score / high)
    final_score = .5 * (global_score / global_threshold + local_score / local_threshold)
    return global_score, final_score


def heatmap(scores, thresholds):
    low, high, *_ = thresholds
    return .5 * (scores.low_map / low + scores.high_map / high)
