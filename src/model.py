"""Construct the shadow model from the trained diffuse splats."""

import torch

from sh_lighting import quaternions_to_normal


def initialize_shadow_splats(diffuse_splats, camera_positions):
    """Copy the diffuse scene and learn only RGB albedo and SH radiance transfer."""
    shadow_splats = torch.nn.ParameterDict({
        name: torch.nn.Parameter(value.detach().clone(), requires_grad=(name == "albedo"))
        for name, value in diffuse_splats.items()
    })

    with torch.no_grad():
        normals = quaternions_to_normal(shadow_splats["quats"])
        # Section 2 flips normals towards each rendering camera. Transfer is view independent.
        # Fix the sign once using the nearest training camera, as in the earlier shadow stage.
        camera_positions = torch.as_tensor(camera_positions, device=normals.device, dtype=normals.dtype)
        means = shadow_splats["means"]
        nearest = torch.cat([torch.cdist(chunk, camera_positions).argmin(dim=1)
                             for chunk in means.split(4096)])
        to_camera = camera_positions[nearest] - means
        normals = torch.where((normals * to_camera).sum(-1, keepdim=True) < 0, -normals, normals)

        # Expand the existing diffuse irradiance equation into nine transfer coefficients.
        x, y, z = normals.unbind(-1)
        c1, c2, c3, c4, c5 = 0.429043, 0.511664, 0.743125, 0.886227, 0.247708
        radiance_transfers = torch.stack([
            torch.full_like(x, c4), 2*c2*y, 2*c2*z, 2*c2*x,
            2*c1*x*y, 2*c1*y*z, c3*z*z-c5, 2*c1*x*z, c1*(x*x-y*y)
        ], dim=1)
    shadow_splats["radiance_transfers"] = torch.nn.Parameter(radiance_transfers)
    # Albedo and transfer learning rates from shadow_splat.ipynb.
    shadow_optimizers = {
        name: torch.optim.Adam([{"params": shadow_splats[name], "lr": 2.5e-3}], eps=1e-15)
        for name in ("albedo", "radiance_transfers")
    }
    return shadow_splats, shadow_optimizers
