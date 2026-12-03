"""Rasterization of the Gaussian scene."""

import torch
import math
from gsplat import rasterization_2dgs
from sh_lighting import sh_irradiance, quaternions_to_normal, linear_to_srgb


def render_splats(splats, viewmats, Ks, width, height, lighting=None, albedo_only=False,
                  render_mode="RGB", sh_degree=None, distloss=False, scale_albedo=None):
    """Rasterize splats, returning gsplat's images and auxiliary outputs."""
    if "albedo" in splats:
        albedo = splats["albedo"].sigmoid()
        if scale_albedo is not None:
            albedo = albedo * scale_albedo
        if albedo_only:
            colors = albedo.unsqueeze(0).expand(len(viewmats), -1, -1)
        elif "radiance_transfers" in splats:
            if lighting is None:
                raise ValueError("Transfer splats require environment lighting.")
            # From shadow_splat.ipynb: replace analytical irradiance with learned transfer.
            # Both stages use the Task 1 SH convention and sRGB conversion.
            irradiance = torch.sum(splats["radiance_transfers"].unsqueeze(-1) * lighting, dim=1)
            colors = linear_to_srgb(albedo * irradiance.clamp_min(0))
            colors = colors.unsqueeze(0).expand(len(viewmats), -1, -1)
        else:
            if lighting is None:
                raise ValueError("Diffuse splats require environment lighting.")
            normals = quaternions_to_normal(splats["quats"])
            # Match the camera-facing normal convention of the original trainer.
            camera_positions = torch.linalg.inv(viewmats)[:, :3, 3]
            cam_to_gauss = splats["means"][None] - camera_positions[:, None]
            facing = (normals[None] * cam_to_gauss).sum(-1, keepdim=True) > 0
            normals = torch.where(facing, -normals[None], normals[None])
            irradiance = torch.stack([sh_irradiance(n, lighting) for n in normals])
            colors = linear_to_srgb(albedo[None] * irradiance.clamp_min(0))
        sh_degree = None
    else:
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        if sh_degree is None:
            sh_degree = math.isqrt(colors.shape[1]) - 1
    return rasterization_2dgs(
        splats["means"], splats["quats"], splats["scales"].exp(), splats["opacities"].sigmoid(),
        colors, viewmats, Ks, width, height,
        sh_degree=sh_degree,
        render_mode=render_mode,
        distloss=distloss,
        backgrounds=splats["means"].new_zeros((len(viewmats), 3)),
    )
