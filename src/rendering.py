"""Rasterization of the Gaussian scene."""

import torch
from gsplat import rasterization_2dgs


def render_splats(splats, viewmats, Ks, width, height):
    """Rasterize splats, returning gsplat's images and auxiliary outputs."""
    return rasterization_2dgs(
        splats["means"], splats["quats"], splats["scales"].exp(), splats["opacities"].sigmoid(),
        torch.cat([splats["sh0"], splats["shN"]], dim=1), viewmats, Ks, width, height,
        sh_degree=2,
    )
