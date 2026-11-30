import torch
import torch.nn.functional as F


def sh_irradiance(normals, L):
    """
    Calculates diffuse irradiance from 9 SH lighting coefficients using eq 13 of
    'An Efficient Representation for Irradiance Environment maps' (Ramamoorthi and
    Hanrahan (2001))
    normals: [N,3] unit normals in world space
    L: [9,3] SH coefficients in the order:
    1, y, z, x, xy, yz, 3z^2-1, xz, x^2-y^2.
    Returns: [N,3] irradiance
    """
    c1, c2, c3,c4, c5 = 0.429043, 0.511664, 0.743125, 0.886227, 0.247708
    x, y, z = normals[:, 0:1], normals[:, 1:2], normals[:, 2:3]
    E = (c1 * L[8] * (x*x - y*y) + c3 * L[6] * z*z + c4 * L[0] - c5*L[6]
         + 2*c1 * (L[4] * x * y + L[7] * x * z + L[5]*y*z)
         + 2*c2 * (L[3] * x + L[1] * y + L[2] * z))
    return E

def linear_to_srgb(colour):
    """
    Converts a linear colour value to sRGB colour value.
    Training images are stored in sRGB so converts renders for valid comparison
    """
    return torch.where(colour <= 0.0031308, 12.92*colour, 1.055*colour.clamp(min=0.0031308)**(1/2.4) - 0.055)


def quaternions_to_normal(quat):
    """
    Gets normal of each 2DGS splat from its quaternion.
    quat: [N,4] quaternions in order (w,x,y,z)
    returns: [N,3] unit normals in world space
    """
    q = F.normalize(quat, dim = -1)
    w,x,y,z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    normal = torch.stack([2*x*z + 2*w*y,
                          2*y*z - 2*w*x,
                          1-2*x*x-2*y*y], dim=-1)
    return normal