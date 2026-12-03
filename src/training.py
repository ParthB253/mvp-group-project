"""Training loop for the conventional 2D Gaussian scene."""

import torch
from collections.abc import Mapping
from gsplat import DefaultStrategy
from tqdm.auto import trange

from .rendering import render_splats


def train_splats(splats, optimizers, train_dataset, device, max_steps=2_000, on_render=None, lighting=None,
                 *, depth_normal_start=None, normal_lambda=0.05, lighting_optimizer=None,
                 train_geometry=True):
    """Train splats, or fit only their appearance when geometry is frozen."""
    if train_geometry:
        strategy = DefaultStrategy(key_for_gradient="gradient_2dgs")
        strategy.check_sanity(splats, optimizers)
        strategy_state = strategy.initialize_state()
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
        use_depth_normals = train_geometry and depth_normal_start is not None and step >= depth_normal_start
        (
            renders,
            alphas,
            normals,
            normals_from_depth,
            render_distort,
            render_median,
            info,
        ) = render_splats(splats, viewmats, Ks, width, height, lighting=current_lighting,
                          render_mode="RGB+D" if use_depth_normals else "RGB")
        renders = renders[..., :3]

        if train_geometry:
            strategy.step_pre_backward(splats, optimizers, strategy_state, step, info)

        rgb_loss = torch.nn.functional.l1_loss(renders, target_rgb)
        loss = rgb_loss
        if train_geometry:
            alpha_loss = torch.nn.functional.l1_loss(alphas, target_alpha)
            loss = loss + 0.5 * alpha_loss
        if use_depth_normals:
            # Depth-normal consistency from simple_trainer_relight.Runner.train.
            normals_from_depth = normals_from_depth * alphas.detach()
            normal_error = 1 - (normals * normals_from_depth).sum(dim=-1)
            loss += normal_lambda * normal_error.mean()
        elif train_geometry and depth_normal_start is None:
            target_normals = data["normal"].to(device)
            normal_similarity = torch.sum(
                torch.nn.functional.normalize(normals, dim=-1) * target_normals, dim=-1
            )
            normal_loss = ((1 - normal_similarity) * alphas.squeeze(-1)).mean()
            loss += 0.5 * normal_loss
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

        if on_render is not None and step % 50 == 0:
            on_render(step, renders.detach())
        progress_bar.set_description(f"loss={loss.item():.3f}")
