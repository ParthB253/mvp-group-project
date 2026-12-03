"""Notebook training preview and comparison plots."""

from pathlib import Path

import torch
import matplotlib.pyplot as plt
from IPython.display import display
from PIL import Image

from sh_lighting import linear_to_srgb
from . import dataset, evaluation


class TrainingPreview:
    """Display the most recent training render in one notebook output."""

    def __init__(self):
        self.display_handle = None

    def __call__(self, step, renders):
        image = Image.fromarray((renders.clamp(0, 1) * 255).squeeze(0).byte().cpu().numpy())
        if self.display_handle is None:
            self.display_handle = display(image, display_id=True)
        else:
            self.display_handle.update(image)


@torch.no_grad()
def show_shadow_comparison(diffuse_splats, shadow_splats, parser, lighting_maps, comparison_lights):
    """Compare both models under the same environments on the first test camera."""
    fig, axes = plt.subplots(len(comparison_lights), 3, figsize=(12, 4 * len(comparison_lights)),
                             squeeze=False)
    for row, name in zip(axes, comparison_lights):
        sample = dataset.Dataset(parser, split="test", env_map_name=name)[0]
        diffuse_render, *_ = evaluation.render_view(diffuse_splats, sample, lighting=lighting_maps[name])
        shadow_render, *_ = evaluation.render_view(shadow_splats, sample, lighting=lighting_maps[name])
        for ax, image, title in zip(
            row, [sample["image"] / 255, diffuse_render, shadow_render],
            [f"Ground truth: {name}", "Section 2: diffuse", "Section 3: learned transfer"]
        ):
            ax.imshow(image.clamp(0, 1))
            ax.set_title(title)
            ax.axis("off")
    plt.tight_layout()
    plt.show()

    diffuse_albedo, *_ = evaluation.render_view(diffuse_splats, sample, albedo_only=True)
    shadow_albedo, *_ = evaluation.render_view(shadow_splats, sample, albedo_only=True)
    gt_albedo, _ = dataset.add_black_background(Path(parser.splits["test"]["path"][0]).parent / "albedo.png")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, image, title in zip(
        axes, [torch.from_numpy(gt_albedo / 255.0), diffuse_albedo, shadow_albedo],
        ["Ground truth albedo", "Section 2 albedo", "Section 3 albedo"]
    ):
        ax.imshow(linear_to_srgb(image).clamp(0, 1))
        ax.set_title(title)
        ax.axis("off")
    plt.show()
