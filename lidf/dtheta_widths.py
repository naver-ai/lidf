# LiDF
# Copyright (c) 2026-present NAVER Cloud Corp.
# Apache-2.0
"""Turn a PCA scan into per-layer d_theta widths (rounded to multiples of 128, floor 128).

Input: lidf.pca output (pca_results_<N>.json), the mean cosine on a grid of ranks per layer;
d_theta is linearly interpolated between grid points. The per-model summary in the
columns of results/scan_58_models.csv (sigma_99, ...) is printed as well.

Usage:
    python -m lidf.dtheta_widths --pca_results <PCA_OUTPUT_ROOT>/pca_qwen25_3b/pca_results_100000.json \
        --intermediate 11008 --theta 0.99
"""

import argparse
import json

import numpy as np


def round128(x: float) -> int:
    """Round to the nearest multiple of 128 with a floor of 128."""
    return max(128, int(round(x / 128)) * 128)


def interp_dtheta(layer: dict, theta: float) -> float:
    """Smallest rank at which the interpolated mean cosine reaches theta.

    Only the measured grid is used (as for results/): the first grid rank if it already reaches
    theta, the last grid rank if none does.

    Args:
        layer: {rank: {"cos_sim": float, ...}} for one layer, as written by lidf.pca.
        theta: Cosine threshold.

    Returns:
        Interpolated (unrounded) d_theta.
    """
    pts = sorted((int(d), v["cos_sim"]) for d, v in layer.items())
    if pts[0][1] >= theta:
        return float(pts[0][0])
    for (d0, c0), (d1, c1) in zip(pts, pts[1:]):
        if c1 >= theta:
            return d0 + (theta - c0) / (c1 - c0) * (d1 - d0)
    return float(pts[-1][0])


def scan_summary(dthetas: list[float], intermediate: int) -> dict:
    """Per-model summary of unrounded d_theta, as in the columns of results/scan_58_models.csv.

    Args:
        dthetas: Unrounded d_theta per layer.
        intermediate: Teacher FFN width D.

    Returns:
        Column name -> value, rounded to the CSV precision.
    """
    r = np.asarray(dthetas) / intermediate
    n = len(r)
    t = n // 3
    early, middle, late = r[:t].mean(), r[t:n - t].mean(), r[n - t:].mean()
    return {
        "sigma_99": round(float(r.std()), 4),
        "edge_early_mean": round(float(early), 4),
        "middle_mean": round(float(middle), 4),
        "edge_late_mean": round(float(late), 4),
        "middle_heavy_mean_criterion": int(middle > early and middle > late),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pca_results", type=str, required=True, help="pca_results_<N>.json from lidf.pca")
    parser.add_argument("--intermediate", type=int, required=True, help="Teacher FFN width")
    parser.add_argument("--theta", type=float, default=0.99)
    args = parser.parse_args()

    res = json.load(open(args.pca_results))
    dthetas = [interp_dtheta(res[str(l)], args.theta) for l in range(len(res))]
    widths = [round128(d) for d in dthetas]
    print(json.dumps({"PCA_DIMS": widths, "sum": sum(widths)}))
    print(json.dumps(scan_summary(dthetas, args.intermediate)))


if __name__ == "__main__":
    main()
