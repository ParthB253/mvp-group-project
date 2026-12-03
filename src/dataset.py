import json
import os
import numpy as np
import imageio.v2 as imageio
import torch
from PIL import Image
import glob


def add_black_background(path, size = None):
    """
    Loads an RGBA image and places it on a black background to handle the transparent background
    path: path to RGBA image
    size: optional image
    returns:
        image: [H,W,3] float
        alpha: [H,W,3] float
    """
    img = imageio.imread(path)
    if size is not None:
        img = np.array(Image.fromarray(img).resize(size, Image.Resampling.BICUBIC))
    img = img.astype(np.float32) /255.0
    rgb = img[:,:,:3]
    alpha = img[:,:,3:4]
    out= rgb * alpha
    return out * 255.0, alpha


def check_alignment(cameratoworld):
    """
    Only used for debugging
    """
    view = cameratoworld[:, :3, 2]
    cam_pos = cameratoworld[:, :3, 3]
    to_obj = -cam_pos
    to_obj = to_obj / np.linalg.norm(to_obj, axis=1, keepdims=True)
    prod = (view * to_obj).sum(axis=1)
    print(f"z-alignment {prod.min()}")
    down = cameratoworld[:, :3, 1]
    down  = down @ np.array([0,0,-1])
    print(f"y-alignment {down.min()}")


def get_rgba_images(path):
    """
    Finds the relit ground-truth images in a test folder.
    Returns: dict {light_name: image_path}
    """
    scene_to_image = {}
    rgbas = glob.glob(os.path.join(path, "rgba_*.png"))
    for img_path in rgbas:
        filename = os.path.basename(img_path)
        filename = os.path.splitext(filename)[0]
        filename = filename.removeprefix("rgba_")
        scene_to_image[filename] = img_path
    return scene_to_image


def common_env_maps(parser, env_map_dir):
    """Find HDRs with matching RGB targets for every training and test view."""
    names = {os.path.splitext(name)[0] for name in os.listdir(env_map_dir)
             if name.endswith(".hdr")}
    for split in ("train", "test"):
        for path in parser.splits[split]["path"]:
            names.intersection_update(get_rgba_images(os.path.dirname(path)))
    return sorted(names)


def get_normals(path, size=None):
    """
    Loads the ground truth normal map of a test frame
    Returns: [H,W,3] world-space unit normals
    """
    normal_path = f"{path}/normal.png"
    normal_map = imageio.imread(normal_path)[:, :, :3]
    if size is not None:
        normal_map = np.array(Image.fromarray(normal_map).resize(size, Image.Resampling.BICUBIC))
    normals = ((normal_map / 255) * 2) - 1
    normals = normals / (np.linalg.norm(normals, axis=2, keepdims=True)+1e-8)
    return normals


class Parser:
    """
    Reads the camera information for every split with the same attributes as gsplat's COLMAP Parser
    data_dir: dataset folder
    factor: image downscale factor
    normalize: unused
    test_every: keeps every x frame of the val split
    """
    def __init__(self, data_dir, factor = 1, normalize = False, test_every = 8):
        self.data_dir = data_dir
        self.factor = factor

        self.splits = {}
        angle = None
        for split in ["train", "val", "test"]:
            name =  f"transforms_{split}.json"

            path, c2ws, split_angle = Parser.get_split(data_dir, name)
            if split == "val":
                path = path[::test_every]
                c2ws = c2ws[::test_every]
            if split == "train":
                angle = split_angle
            self.splits[split] = {"path": path, "c2ws": c2ws}

        h,w = imageio.imread(self.splits["train"]["path"][0]).shape[:2]
        self.h = h//self.factor
        self.w = w//self.factor
        self.K = Parser.get_intrinsics(angle, self.w, self.h)
        
        self.Ks_dict = {0: self.K} #only one camera
        self.imsize_dict = {0: (self.w, self.h)}
        self.camtoworlds = self.splits["train"]["c2ws"]

        #will not be used as TensoIR has no point cloud, but exists so Parser has same attributes as gsplat
        self.points = np.zeros((0,3))
        self.points_rgb = np.zeros((0,3), dtype=np.uint8)

        cam_pos = self.splits["train"]["c2ws"][:, :3, 3]
        self.scene_scale = float(np.max(np.linalg.norm(cam_pos - cam_pos.mean(axis=0), axis = 1)))

    @staticmethod
    def get_split(data_dir, json_name):
        """
        Reads one split's json and returns its image path, camera-to-world matrices and horizontal field of view.
        Json stores Blender cameras, gsplat expects OpenCV cameras so flip the y and z axis
        """
        with open(os.path.join(data_dir, json_name)) as f:
            metadata = json.load(f)

        paths = []
        c2ws = []
        for frame in metadata["frames"]:
            paths.append(os.path.join(data_dir, frame["file_path"]) + ".png")
            transform = np.array(frame["transform_matrix"])
            transform[:3, 1:3] *= -1
            c2ws.append(transform)

        return paths, np.stack(c2ws), metadata["camera_angle_x"]

    @staticmethod
    def get_intrinsics(angle, W, H):
        focal = (W/2)/np.tan(angle/2)
        k_intrinsic = np.array([[focal, 0, W/2], [0, focal, H/2], [0, 0, 1]], dtype=np.float32)
        return k_intrinsic



class Dataset:
    """
    Returns one view at a time in the format gsplat's trainer expects.
    parser: A instance of the Parser class above
    split: "train", "val" or "test"
    patch_size, load_depths: unused match gsplat's Dataset arguments
    load_ground truth: also loads albedo, normals and relit images
    normal_prior_dir: folder of DSINE normal priors, only needed for the monocular normal loss extension
    """
    def __init__(self, parser, split = "train", patch_size = None, load_depths = False, load_ground_truth = False,
                 normal_prior_dir = None, load_normals = False, env_map_name = None,
                 return_env_map = False):
        self.parser = parser
        self.split = split
        self.patch_size = patch_size
        self.load_depth = load_depths
        self.paths = parser.splits[self.split]["path"]
        self.c2ws = parser.splits[self.split]["c2ws"]
        self.load_ground_truth = load_ground_truth
        self.normal_prior_dir = normal_prior_dir
        self.load_normals = load_normals
        self.env_map_name = env_map_name
        self.return_env_map = return_env_map

    def __len__(self):
        return len(self.paths)


    def __getitem__(self, idx):
        """
        Returns a dict for view idx:
        camtowrld: [4,4] OpenCV camera-to-world matrix
        K: [3,3] intrinsics
        image: [H,W,3] on a black background
        image_id: idx
        albedo: [H,W,3]
        normal: [H,W,3] world-space unit normals
        rgba_images: dict {light_name: [H,W,3] image under that light}
        prior_normal: [H,W,3] DSINE normal prior in world space
        """
        size = None
        if self.parser.factor > 1:
            size = (self.parser.w, self.parser.h)

        image_path = self.paths[idx]
        if self.env_map_name is not None:
            image_path = os.path.join(os.path.dirname(image_path), f"rgba_{self.env_map_name}.png")
        img, alpha = add_black_background(image_path, size=size)

        view_data = {
            "camtoworld": torch.from_numpy(self.c2ws[idx]).float(),
            "K": torch.from_numpy(self.parser.K).float(),
            "image": torch.from_numpy(img).float(),
            "image_id": idx,
            "alpha": torch.from_numpy(alpha).float()
        }
        if self.return_env_map:
            view_data["env_map_name"] = self.env_map_name

        if self.load_normals and not self.load_ground_truth:
            folder = os.path.dirname(self.paths[idx])
            view_data["normal"] = torch.from_numpy(get_normals(folder, size=size)).float()

        if self.load_ground_truth:
            folder = os.path.dirname(self.paths[idx])
            eval_items = {
                "albedo": torch.from_numpy(add_black_background(folder + "/albedo.png")[0]),
                "normal": torch.from_numpy(get_normals(folder)).float(),
                "rgba_images": {lighting: torch.from_numpy(add_black_background(path)[0]) for (lighting, path) in get_rgba_images(folder).items()}
            }
            view_data.update(eval_items)
        if self.normal_prior_dir:
            prior_normal = {
                "prior_normal": torch.load(f"{self.normal_prior_dir}/{idx}.pt")
            }
            view_data.update(prior_normal)

        return view_data
