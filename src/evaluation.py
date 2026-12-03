"""TensoIR evaluation adapted from 2dgs_training.ipynb."""

import json
import math
import statistics
from pathlib import Path

import torch
from tqdm.auto import tqdm

from evaluation_metrics import (
    compare_normals, compare_normals_with_background, compare_albedos,
    compute_albedo_ratio, prepare_albedos, predict_to_white, gt_to_white,
)
from .rendering import render_splats


class ImageMetrics:
    """PSNR, SSIM and both LPIPS variants from the original evaluation notebook."""

    def __init__(self, device):
        from torchmetrics.image import StructuralSimilarityIndexMeasure
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        self.device = device
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
        self.lpips_alex = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).to(device)
        self.lpips_vgg = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True).to(device)
        self.ssim.eval()
        self.lpips_alex.eval()
        self.lpips_vgg.eval()

    @torch.no_grad()
    def __call__(self, gt_image, pred_image):
        mse = ((pred_image - gt_image) ** 2).mean().item()
        pred = pred_image.permute(2, 0, 1)[None].to(self.device)
        gt = gt_image.permute(2, 0, 1)[None].to(self.device)
        scores = {
            "psnr": psnr(mse),
            "ssim": self.ssim(pred, gt).item(),
            "lpips_alex": self.lpips_alex(pred, gt).item(),
            "lpips_vgg": self.lpips_vgg(pred, gt).item(),
        }
        for metric in (self.ssim, self.lpips_alex, self.lpips_vgg):
            metric.reset()
        return scores


def psnr(mse):
    return -10 * math.log10(max(mse, 1e-12))


@torch.no_grad()
def render_view(splats, view, lighting=None, albedo_only=False, scale_albedo=None):
    """Use the shared renderer for baseline, diffuse and shadow evaluation."""
    device = splats["means"].device
    camera = torch.linalg.inv(view["camtoworld"])[None].to(device)
    K = view["K"][None].to(device)
    height, width = view["image"].shape[:2]
    rgb, alpha, normals, *_ = render_splats(
        splats, camera, K, width, height, lighting=lighting,
        albedo_only=albedo_only, scale_albedo=scale_albedo,
    )
    return rgb[0].clamp(0, 1).cpu(), alpha[0].cpu(), normals[0].cpu()


@torch.no_grad()
def get_albedo_ratio(splats, testset, sample_num=20):
    """Original per-channel median tint correction, fit on up to 20 test views."""
    sample_num = min(sample_num, len(testset))
    interval = len(testset) // sample_num
    indices = [i * interval for i in range(sample_num)]
    pred_albedos, gt_albedos, gt_alphas = [], [], []
    for idx in indices:
        view = testset[idx]
        rgb, _, _ = render_view(splats, view, albedo_only=True)
        pred_albedos.append(rgb)
        gt_albedos.append(view["albedo"] / 255.0)
        gt_alphas.append(view["alpha"])
    return compute_albedo_ratio(pred_albedos, gt_albedos, gt_alphas)


def _mean_scores(scores):
    return {key: statistics.mean(values) for key, values in scores.items()}


def _append_scores(scores, values):
    for metric, value in values.items():
        scores.setdefault(metric, []).append(value)


def _normal_summary(errors):
    return {"mean": statistics.mean(errors), "median": statistics.median(errors),
            "per_view_error": errors}


@torch.no_grad()
def evaluate_model(name, splats, testset, metrics, output_dir, *, capture_lighting=None,
                   lighting_maps=None, held_out_lights=()):
    """Evaluate all test views, retaining the earlier notebook's metric conventions.

    Capture-light NVS uses the model's own lighting (known for the shadow model).
    Relighting uses known HDR coefficients, with raw and tint-corrected scores.
    Both relightable models are compared on the same held-out environments.
    """
    relightable = "albedo" in splats
    normal_object_errors = []
    normal_full_image_errors = []
    scores = {}
    if relightable:
        albedo_ratio = get_albedo_ratio(splats, testset)
        albedo_ratio_gpu = albedo_ratio.to(splats["means"].device)
        original_albedo_mse, corrected_albedo_mse = [], []
        corrected_albedo_scores = {}
        relighting_scores = {light: {} for light in lighting_maps}
        corrected_relighting_scores = {light: {} for light in lighting_maps}
        brightness = {light: [] for light in lighting_maps}

    for view in tqdm(testset, total=len(testset), desc=name):
        gt_alpha = view["alpha"]
        rgb, alpha, normals = render_view(splats, view, lighting=capture_lighting)
        normal_full_image_errors.append(compare_normals_with_background(normals, view["normal"], alpha, gt_alpha))
        normal_object_errors.append(compare_normals(normals, view["normal"], gt_alpha))
        # Novel-view synthesis uses the white composite from 2dgs_training.ipynb.
        _append_scores(scores, metrics(gt_to_white(view["image"], gt_alpha),
                                      (rgb + (1 - alpha)).clamp(0, 1)))

        if not relightable:
            continue
        gt_albedo = view["albedo"] / 255.0
        albedo, _, _ = render_view(splats, view, albedo_only=True)
        original_albedo_mse.append(compare_albedos(albedo, gt_albedo, gt_alpha, torch.ones(3)))
        corrected_albedo_mse.append(compare_albedos(albedo, gt_albedo, gt_alpha, albedo_ratio))
        pred_albedo, gt_albedo_white = prepare_albedos(albedo, gt_albedo, gt_alpha, albedo_ratio)
        albedo_similarity = metrics(gt_albedo_white, pred_albedo)
        # The original protocol uses gamma-corrected MSE for albedo PSNR.
        albedo_similarity.pop("psnr")
        _append_scores(corrected_albedo_scores, albedo_similarity)

        object_mask = gt_alpha[..., 0] > 0.5
        for light, lighting in lighting_maps.items():
            gt_image = gt_to_white(view["rgba_images"][light], gt_alpha)
            relit_rgb, relit_alpha, _ = render_view(splats, view, lighting=lighting)
            pred_image = predict_to_white(relit_rgb, relit_alpha)
            _append_scores(relighting_scores[light], metrics(gt_image, pred_image))
            brightness[light].append((pred_image[object_mask].mean() /
                                      gt_image[object_mask].mean().clamp_min(1e-8)).item())
            # Retain the original GT-albedo alignment protocol as a second metric.
            relit_rgb, relit_alpha, _ = render_view(
                splats, view, lighting=lighting, scale_albedo=albedo_ratio_gpu
            )
            _append_scores(corrected_relighting_scores[light],
                           metrics(gt_image, predict_to_white(relit_rgb, relit_alpha)))

    results = {
        "model": name,
        "normal_object_errors": _normal_summary(normal_object_errors),
        "normal_tensoir_protocol": _normal_summary(normal_full_image_errors),
        "similarity_scores": {"average": _mean_scores(scores), "per_view": scores},
    }
    if relightable:
        relighting_summary = {
            light: {"mean": _mean_scores(relighting_scores[light]),
                    "per_view": relighting_scores[light],
                    "mean_brightness_ratio": statistics.mean(brightness[light]),
                    "tint_corrected_mean": _mean_scores(corrected_relighting_scores[light]),
                    "tint_corrected_per_view": corrected_relighting_scores[light]}
            for light in lighting_maps
        }
        results["albedo"] = {
            "ratio": albedo_ratio.tolist(),
            "psnr_tint_corrected": psnr(statistics.mean(corrected_albedo_mse)),
            "psnr_original": psnr(statistics.mean(original_albedo_mse)),
            "tinted_scores": {"average": _mean_scores(corrected_albedo_scores),
                              "per_view": corrected_albedo_scores},
            "original_mse_per_view": original_albedo_mse,
            "corrected_mse_per_view": corrected_albedo_mse,
        }
        results["relighting"] = {
            "unseen_lighting": list(held_out_lights),
            "unseen_lighting_scores": {
                metric: statistics.mean(relighting_summary[light]["mean"][metric] for light in held_out_lights)
                for metric in scores
            },
            "tint_corrected_unseen_lighting_scores": {
                metric: statistics.mean(relighting_summary[light]["tint_corrected_mean"][metric]
                                        for light in held_out_lights)
                for metric in scores
            },
            "per_light": relighting_summary,
        }

    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    with (path / f"{name}.json").open("w") as f:
        json.dump(results, f, indent=2)
    return results


def summary_table(all_results):
    """Build the original metric table, adding raw albedo and held-out relighting."""
    import pandas as pd

    rows = []
    for name, results in all_results.items():
        row = {("", "Model"): name,
               ("Normals (degrees)", "MAE TensoIR"): results["normal_tensoir_protocol"]["mean"],
               ("Normals (degrees)", "MAE object"): results["normal_object_errors"]["mean"]}
        for metric, value in results["similarity_scores"]["average"].items():
            row[("Novel view", metric)] = value
        if "albedo" in results:
            row[("Albedo", "PSNR raw")] = results["albedo"]["psnr_original"]
            row[("Albedo", "PSNR aligned")] = results["albedo"]["psnr_tint_corrected"]
            for metric, value in results["albedo"]["tinted_scores"]["average"].items():
                row[("Albedo", f"{metric} aligned")] = value
            for metric, value in results["relighting"]["unseen_lighting_scores"].items():
                row[("Held-out relighting", metric)] = value
            for metric, value in results["relighting"]["tint_corrected_unseen_lighting_scores"].items():
                row[("Held-out relighting (aligned)", metric)] = value
        rows.append(row)

    table = pd.DataFrame(rows).set_index(("", "Model"))
    table.index.name = "Model"
    table.columns = pd.MultiIndex.from_tuples(table.columns)
    return table


def relighting_table(all_results):
    """Report raw and aligned per-light PSNR and raw brightness, as in the original notebook."""
    import pandas as pd

    rows = []
    for name, result in all_results.items():
        if "relighting" not in result:
            continue
        relighting = result["relighting"]
        for light, scores in relighting["per_light"].items():
            rows.append({"Model": name, "Light": light,
                         "Held out by both models": light in relighting["unseen_lighting"],
                         **scores["mean"], "aligned PSNR": scores["tint_corrected_mean"]["psnr"],
                         "brightness ratio": scores["mean_brightness_ratio"]})
    return pd.DataFrame(rows)
