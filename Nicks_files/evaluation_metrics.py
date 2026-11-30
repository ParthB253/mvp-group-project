import torch


def compare_normals(pred_normal, gt_normal, alpha):
    pred_normal = pred_normal/(torch.linalg.norm(pred_normal, dim=-1, keepdim=True) + 1e-8)
    gt_normal = gt_normal/ (torch.linalg.norm(gt_normal, dim=-1, keepdim=True) + 1e-8)
    cos = (pred_normal * gt_normal).sum(dim=-1).clamp(-1.0, 1.0)
    angle_diff = torch.rad2deg(torch.arccos(cos))
    mask = alpha[:, :, 0] > 0.5
    error = angle_diff[mask].mean().item()

    return error


def compare_normals_with_background(pred_normal, gt_normal, pred_alpha, gt_alpha):
    up = torch.tensor([0,0,1])
    pred_normal = pred_normal + (1-pred_alpha) * up
    pred_normal = pred_normal / (torch.linalg.norm(pred_normal, dim=-1, keepdim=True) + 1e-8)
    gt_normal = gt_normal * gt_alpha + (1-gt_alpha) * up
    gt_normal = gt_normal / (torch.linalg.norm(gt_normal, dim=-1, keepdim=True) + 1e-8)
    cos = (pred_normal * gt_normal).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(cos)).mean().item()


def compare_albedos(pred_albedo, gt_albedo, gt_alpha, ratio):
    pred_on_white, gt_on_white = prepare_albedos(pred_albedo, gt_albedo, gt_alpha, ratio)
    return (((pred_on_white ** (1 / 2.2)) - (gt_on_white ** (1 / 2.2))) ** 2).mean().item()

def prepare_albedos(pred_albedo, gt_albedo, gt_alpha, ratio):
    mask = gt_alpha[:, :, 0] > 0.5
    pred_white_bkg = torch.ones_like(gt_albedo)
    pred_white_bkg[mask] = (ratio* pred_albedo[mask]).clamp(0,1)
    gt_white_bkg = (gt_albedo + (1-gt_alpha)).clamp(0,1)
    return pred_white_bkg, gt_white_bkg

def compute_albedo_ratio(pred_albedo, gt_albedo, gt_alpha):
    pred_pixels, gt_pixels = [], []
    for pred, gt, alpha in zip(pred_albedo, gt_albedo, gt_alpha):
        mask = alpha[:, :, 0] > 0.5
        pred_pixels.append(pred[mask])
        gt_pixels.append(gt[mask])
    pred_pixels = torch.cat(pred_pixels)
    gt_pixels = torch.cat(gt_pixels)
    ratio = gt_pixels / pred_pixels.clamp(min = 1e-6)
    return ratio.median(dim=0).values


def predict_to_white(render, alpha):
    mask = alpha[:, :, 0] > 0.5
    white_bkg = torch.ones_like(render)
    white_bkg[mask] = (render[mask]/alpha[mask]).clamp(0,1)
    return white_bkg


def gt_to_white(image, alpha):
    image = image / 255.0
    white_bkg_image = (image + (1-alpha)).clamp(0,1)
    return white_bkg_image