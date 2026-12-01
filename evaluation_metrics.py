import torch


def compare_normals(pred_normal, gt_normal, alpha):
    """
    Calculate mean angular error between the predicted normal map and ground truth normal map over object only
    pred_normal, gt_normal: [H,W, 3] world-space normals
    alpha: [H,W,1] ground-truth alpha; pixels with alpha >0.5 count as the object
    returns: float, mean error in degrees
    """

    pred_normal = pred_normal/(torch.linalg.norm(pred_normal, dim=-1, keepdim=True) + 1e-8)
    gt_normal = gt_normal/ (torch.linalg.norm(gt_normal, dim=-1, keepdim=True) + 1e-8)
    cos = (pred_normal * gt_normal).sum(dim=-1).clamp(-1.0, 1.0)
    angle_diff = torch.rad2deg(torch.arccos(cos))
    mask = alpha[:, :, 0] > 0.5
    error = angle_diff[mask].mean().item()

    return error


def compare_normals_with_background(pred_normal, gt_normal, pred_alpha, gt_alpha):
    """
    Compares mean angular error between the predicted normal map and ground truth normal over the whole image following TensoIr
    the background is filled with an "up" normal (0,0,1) leading to smaller MAE as background pixels agree
    pred_normal: [H,W,3] already multiplied by alpha by the rasteriser
    gt_normal: [H,W,3] ground_truth normals
    pred_alpha, gt_alpha: [H,W,1]
    returns: float, mean error in degrees
    """

    up = torch.tensor([0,0,1])
    pred_normal = pred_normal + (1-pred_alpha) * up
    pred_normal = pred_normal / (torch.linalg.norm(pred_normal, dim=-1, keepdim=True) + 1e-8)
    gt_normal = gt_normal * gt_alpha + (1-gt_alpha) * up
    gt_normal = gt_normal / (torch.linalg.norm(gt_normal, dim=-1, keepdim=True) + 1e-8)
    cos = (pred_normal * gt_normal).sum(dim=-1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(cos)).mean().item()


def compare_albedos(pred_albedo, gt_albedo, gt_alpha, ratio):
    """
    Calculates albedo error for one view following TensoIR
    pred_albedo: [H,W,3] linear albedo
    gt_albedo: [H,W,3] ground truth albedo already in range 0-1
    ratio: [3] per_channel scale from compute_albedo_ratio
    returns: float, MSE
    """
    pred_on_white, gt_on_white = prepare_albedos(pred_albedo, gt_albedo, gt_alpha, ratio)
    return (((pred_on_white ** (1 / 2.2)) - (gt_on_white ** (1 / 2.2))) ** 2).mean().item()

def prepare_albedos(pred_albedo, gt_albedo, gt_alpha, ratio):
    """
    Puts the predicted and ground-truth albedos on a white background. The prediction is scaled by the ratio
    and only the object. No gamma is applied as TensoIR does not apply gamma for SSIM and LPIPS.
    Inputs: same as compare_albedos
    returns: (pred_on_white, gt_on_white) both [H,W,3]
    """
    mask = gt_alpha[:, :, 0] > 0.5
    pred_white_bkg = torch.ones_like(gt_albedo)
    pred_white_bkg[mask] = (ratio* pred_albedo[mask]).clamp(0,1)
    gt_white_bkg = (gt_albedo + (1-gt_alpha)).clamp(0,1)
    return pred_white_bkg, gt_white_bkg

def compute_albedo_ratio(pred_albedo, gt_albedo, gt_alpha):
    """
    Per channel scale that algins the predicted albedo with the ground truth removing the albedo-lighting ambiguity
    for evaluation purposes only.
    pred_albedo, gt_albedo, gt_alpha: lists of [H,W,3] [H,W,3] [H,W,1] tenors
    returns: [3] tensor RGB scale
    """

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
    """
    Places a render on a white background as in TensoIR's relighting evaluation
    render: [H,W,3]
    alpha: [H,W,1] predicted alpha, 0-1
    returns: [H,W,3], 0-1
    """
    mask = alpha[:, :, 0] > 0.5
    white_bkg = torch.ones_like(render)
    white_bkg[mask] = (render[mask]/alpha[mask]).clamp(0,1)
    return white_bkg


def gt_to_white(image, alpha):
    """
    Place ground truth image on white background as done in TensoIR
    image: [H,W,3] in 0-255
    alpha: [H,W,1] in 0-1
    returns: [H,W,3] in 0-1
    """
    image = image / 255.0
    white_bkg_image = (image + (1-alpha)).clamp(0,1)
    return white_bkg_image