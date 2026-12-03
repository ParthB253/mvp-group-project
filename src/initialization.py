"""COLMAP initialization for the TensoIR training views."""

import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap
import torch
from sklearn.neighbors import NearestNeighbors


def run_colmap(root, env_map_name):
    """Reconstruct and align a sparse point cloud; return its points and RGBs.

    Re-running removes and rebuilds the dataset's ``colmap_sfm`` directory.
    """
    root = Path(root)
    sfm_dir = root / "colmap_sfm"
    image_dir = sfm_dir / "images"
    database_path = sfm_dir / "database.db"
    sparse_dir = sfm_dir / "sparse"

    # rebuild only this dedicated COLMAP output directory on reruns.
    if sfm_dir.exists():
        shutil.rmtree(sfm_dir)
    image_dir.mkdir(parents=True)
    sparse_dir.mkdir(parents=True)

    with open(root / "transforms_train.json", "r") as f:
        train_frames = json.load(f)["frames"]

    # symlink images from train dirs to colmap image dir
    sfm_input_name = f"rgba_{env_map_name}.png"
    for index, frame in enumerate(train_frames):
        view_dir = root / Path(frame["file_path"]).parent
        source = view_dir / sfm_input_name
        (image_dir / f"{index:03d}.png").symlink_to(source.resolve())

    pycolmap.extract_features(
        database_path=str(database_path),
        image_path=str(image_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
    )
    pycolmap.match_exhaustive(database_path=str(database_path))

    models = pycolmap.incremental_mapping(
        database_path=str(database_path),
        image_path=str(image_dir),
        output_path=str(sparse_dir),
    )

    models = list(models.values()) if isinstance(models, dict) else list(models)
    if not models:
        raise RuntimeError("COLMAP did not produce a reconstruction.")
    reconstruction = max(models, key=lambda model: model.num_reg_images())

    colmap_centers = []
    dataset_centers = []
    registered_images = []

    for index, frame in enumerate(train_frames):
        image = reconstruction.find_image_with_name(f"{index:03d}.png")
        if image is None:  # COLMAP may not register every input image.
            continue

        colmap_centers.append(np.asarray(image.projection_center()).reshape(3))
        registered_images.append(image)
        dataset_centers.append(
            np.asarray(frame["transform_matrix"], dtype=np.float64)[:3, 3]
        )

    if len(colmap_centers) < 3:
        raise RuntimeError("At least three registered images are needed for alignment.")
    dataset_centers = np.asarray(dataset_centers)
    camera_radius = np.median(np.linalg.norm(
        dataset_centers - np.median(dataset_centers, axis=0), axis=1
    ))
    # The default 4-unit tolerance can accept a badly misaligned scene.
    alignment_options = pycolmap.RANSACOptions(
        max_error=0.01 * camera_radius, random_seed=42
    )
    sim3 = pycolmap.estimate_sim3d_robust(
        np.asarray(colmap_centers),
        dataset_centers,
        alignment_options,
    )
    if sim3 is None:
        raise RuntimeError("Could not align the COLMAP reconstruction to the dataset.")

    reconstruction.transform(sim3["tgt_from_src"])

    # The robust alignment excludes incorrectly registered cameras, but their
    # triangulated points remain in the reconstruction unless removed explicitly.
    inliers = np.asarray(sim3["inlier_mask"], dtype=bool)
    bad_image_ids = {image.image_id for image, ok in zip(registered_images, inliers) if not ok}
    print(f"COLMAP alignment: {inliers.sum()}/{len(inliers)} camera inliers")
    original_count = len(reconstruction.points3D)
    bad_point_ids = [
        point_id for point_id, point in reconstruction.points3D.items()
        if any(element.image_id in bad_image_ids for element in point.track.elements)
        or not np.isfinite(point.xyz).all()
    ]
    for point_id in bad_point_ids:
        reconstruction.delete_point3D(point_id)

    # Use a robust, scene-relative radius rather than a Lego-specific bound.
    point_ids = list(reconstruction.points3D.keys())
    if len(point_ids) < 4:
        raise RuntimeError("Too few COLMAP points remain after track filtering.")
    points = np.array([reconstruction.points3D[i].xyz for i in point_ids])
    distances = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    radius_limit = 3.0 * np.quantile(distances, 0.90)
    spatial_outliers = [i for i, d in zip(point_ids, distances) if d > radius_limit]
    for point_id in spatial_outliers:
        reconstruction.delete_point3D(point_id)
    if len(reconstruction.points3D) < 4:
        raise RuntimeError("Too few COLMAP points remain after spatial filtering.")
    print(f"COLMAP points: {original_count} -> {len(reconstruction.points3D)} "
          f"({len(bad_point_ids)} bad tracks, {len(spatial_outliers)} spatial outliers)")

    ply_path = sfm_dir / f"{root.name}_sparse.ply"
    reconstruction.export_PLY(str(ply_path))

    sfm_points = np.array([point.xyz for point in reconstruction.points3D.values()])
    sfm_rgbs = np.array([point.color for point in reconstruction.points3D.values()])
    return sfm_points, sfm_rgbs


def knn(x: torch.Tensor, K: int = 4) -> torch.Tensor:
    x_np = x.cpu().numpy()
    model = NearestNeighbors(n_neighbors=K, metric="euclidean").fit(x_np)
    distances, _ = model.kneighbors(x_np)
    return torch.from_numpy(distances).to(x)


def initial_gaussian_scales(points: torch.Tensor, init_scale=1.0, max_scale_factor=5.0):
    """Keep KNN initialization, but cap isolated points at five median scales."""
    if len(points) < 4 or not torch.isfinite(points).all():
        raise ValueError("At least four finite points are required for KNN initialization.")
    distances = torch.sqrt((knn(points, 4)[:, 1:] ** 2).mean(dim=-1))
    median = distances.median().clamp_min(1e-8)
    return distances.clamp(min=1e-8, max=median * max_scale_factor) * init_scale


C0 = 0.28209479177387814


def rgb_to_sh(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb - 0.5) / C0


def sh0_to_rgb(sh0: torch.Tensor) -> torch.Tensor:
    return sh0 * C0 + 0.5


def initialize_splats(sfm_points, sfm_rgbs, device, init_scale=1.0,
                      scene_scale=1.0, init_opacity=0.1, mode="appearance"):
    """Initialize Gaussian parameters and optimizers from COLMAP points."""
    points = torch.from_numpy(sfm_points).float()
    rgbs = torch.from_numpy(sfm_rgbs / 255.0).float()

    N = points.shape[0]
    dist_avg = initial_gaussian_scales(points, init_scale)
    scales = torch.log(dist_avg).unsqueeze(-1).repeat(1, 3)
    quats = torch.randn((N, 4))
    opacities = torch.logit(torch.full((N,), init_opacity))
    colors = torch.zeros(N, 9, 3)
    colors[:, 0, :] = rgb_to_sh(rgbs)

    params = [
        # name, value, lr
        ("means", torch.nn.Parameter(points), 1.6e-4 * scene_scale),
        ("scales", torch.nn.Parameter(scales), 5e-3),
        ("quats", torch.nn.Parameter(quats), 1e-3),  # simple_trainer_relight.py
        ("opacities", torch.nn.Parameter(opacities), 5e-2),
    ]
    if mode == "appearance":
        params.extend([
            ("sh0", torch.nn.Parameter(colors[:, :1, :]), 2.5e-3),
            ("shN", torch.nn.Parameter(colors[:, 1:, :]), 2.5e-3 / 20),
        ])
    elif mode == "diffuse":
        # Same albedo initialization as simple_trainer_relight.py.
        params.append(("albedo", torch.nn.Parameter(torch.logit(rgbs.clamp(0.01, 0.99))), 2.5e-3))
    else:
        raise ValueError(f"Unknown splat mode: {mode}")

    splats = torch.nn.ParameterDict({name: value for name, value, _ in params}).to(device)
    optimizers: dict[str, torch.optim.Optimizer] = {
        name: torch.optim.Adam(
            [{"params": splats[name], "lr": lr}],
            eps=1e-15,
        )
        for name, _, lr in params
    }
    return splats, optimizers
