"""Training loop for the conventional 2D Gaussian scene."""

import torch
from collections.abc import Mapping
import math
from gsplat import DefaultStrategy
from tqdm.auto import trange

from .rendering import render_splats


def train_splats(splats, optimizers, train_dataset, device, max_steps=2_000, on_render=None, lighting=None,
                 *, depth_normal_start=None, normal_lambda=0.05, lighting_optimizer=None,
                 train_geometry=True, scene_scale=1.0, ssim_lambda=0.2,
                 random_bkgd=True, dist_lambda=0.01):
    """Train splats, or fit only their appearance when geometry is frozen."""
    # Original 30k-step schedule from simple_trainer_relight.Config.adjust_steps.
    step_scale = max_steps / 30_000
    if depth_normal_start is None:
        depth_normal_start = int(7_000 * step_scale)
    dist_start = int(3_000 * step_scale)
    sh_degree_interval = max(1, int(1_000 * step_scale))

    if ssim_lambda:
        from torchmetrics.image import StructuralSimilarityIndexMeasure
        ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    if train_geometry:
        # Densification settings and scene scale from the modified gsplat trainer.
        strategy = DefaultStrategy(
            key_for_gradient="gradient_2dgs",
            prune_opa=0.05, grow_grad2d=0.0002,
            grow_scale3d=0.01, prune_scale3d=0.1,
            refine_start_iter=int(500 * step_scale),
            refine_stop_iter=max(1, int(15_000 * step_scale)),
            reset_every=max(1, int(3_000 * step_scale)),
            refine_every=max(1, int(100 * step_scale)),
        )
        strategy.check_sanity(splats, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)
        # Same means learning-rate schedule as the original trainer.
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
        )
    else:
        # Densification and opacity resets would change the inherited geometry.
        for name in ("means", "scales", "quats", "opacities"):
            if splats[name].requires_grad or name in optimizers:
                raise ValueError(f"{name} must be frozen for appearance-only training.")

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True)
    train_loader_iter = iter(train_loader)
    progress_bar = trange(max_steps)
    for step in progress_bar:
        try:
            data = next(train_loader_iter)
        except StopIteration:
            train_loader_iter = iter(train_loader)
            data = next(train_loader_iter)

        viewmats = torch.linalg.inv(data["camtoworld"].to(device))
        Ks = data["K"].to(device)
        target_rgb = data["image"].to(device) / 255.0
        target_alpha = data["alpha"].to(device)
        height, width = target_rgb.shape[1:3]
        # Section 3 samples known environments; Section 2 learns one shared light.
        current_lighting = lighting[data["env_map_name"][0]] if isinstance(lighting, Mapping) else lighting
        use_depth_normals = train_geometry and step >= depth_normal_start
        use_distortion = train_geometry and dist_lambda > 0 and step >= dist_start
        sh_degree = None
        if "sh0" in splats:
            max_sh_degree = math.isqrt(1 + splats["shN"].shape[1]) - 1
            sh_degree = min(step // sh_degree_interval, max_sh_degree)
        (
            renders,
            alphas,
            normals,
            normals_from_depth,
            render_distort,
            render_median,
            info,
        ) = render_splats(splats, viewmats, Ks, width, height, lighting=current_lighting,
                          render_mode="RGB+D" if use_depth_normals or use_distortion else "RGB",
                          sh_degree=sh_degree, distloss=use_distortion)
        renders = renders[..., :3]

        # From the baseline patch in 2dgs_training.ipynb and simple_trainer_relight.
        # Both RGB inputs are premultiplied on black by the loader/rasterizer.
        if random_bkgd:
            bkgd = torch.rand(1, 3, device=device)
            renders = renders + bkgd * (1.0 - alphas)
            target_rgb = target_rgb + bkgd * (1.0 - target_alpha)

        if train_geometry:
            strategy.step_pre_backward(splats, optimizers, strategy_state, step, info)

        # Original photometric loss: 80% L1, 20% SSIM.
        l1loss = torch.nn.functional.l1_loss(renders, target_rgb)
        loss = l1loss
        if ssim_lambda:
            ssimloss = 1.0 - ssim(target_rgb.permute(0, 3, 1, 2), renders.permute(0, 3, 1, 2))
            loss = l1loss * (1.0 - ssim_lambda) + ssimloss * ssim_lambda
            ssim.reset()
        if use_depth_normals:
            # Depth-normal consistency from simple_trainer_relight.Runner.train.
            normals_from_depth = normals_from_depth * alphas.detach()
            normal_error = 1 - (normals * normals_from_depth).sum(dim=-1)
            loss += normal_lambda * normal_error.mean()
        if use_distortion:
            # Original 2DGS distortion regularizer from simple_trainer_relight.
            loss += dist_lambda * render_distort.mean()
        loss.backward()

        if train_geometry:
            strategy.step_post_backward(splats, optimizers, strategy_state, step, info)

        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        # The shared lighting tensor is independent of per-splat densification.
        if lighting_optimizer is not None:
            lighting_optimizer.step()
            lighting_optimizer.zero_grad(set_to_none=True)
        if train_geometry:
            scheduler.step()

        if on_render is not None and step % 50 == 0:
            on_render(step, renders.detach())
        progress_bar.set_description(f"loss={loss.item():.3f}")
