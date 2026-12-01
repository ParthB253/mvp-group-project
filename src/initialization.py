"""COLMAP initialization for the TensoIR training views."""

import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap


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

    for index, frame in enumerate(train_frames):
        image = reconstruction.find_image_with_name(f"{index:03d}.png")
        if image is None:  # COLMAP may not register every input image.
            continue

        colmap_centers.append(np.asarray(image.projection_center()).reshape(3))
        dataset_centers.append(
            np.asarray(frame["transform_matrix"], dtype=np.float64)[:3, 3]
        )

    if len(colmap_centers) < 3:
        raise RuntimeError("At least three registered images are needed for alignment.")
    sim3 = pycolmap.estimate_sim3d_robust(
        np.asarray(colmap_centers),
        np.asarray(dataset_centers),
    )
    if sim3 is None:
        raise RuntimeError("Could not align the COLMAP reconstruction to the dataset.")

    reconstruction.transform(sim3["tgt_from_src"])

    ply_path = sfm_dir / f"{root.name}_sparse.ply"
    reconstruction.export_PLY(str(ply_path))

    sfm_points = np.array([point.xyz for point in reconstruction.points3D.values()])
    sfm_rgbs = np.array([point.color for point in reconstruction.points3D.values()])
    return sfm_points, sfm_rgbs
