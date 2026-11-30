import torch
import torch.nn.functional as F

def sh_irradiance(normals, L):
    c1, c2, c3,c4, c5 = 0.429043, 0.511664, 0.743125, 0.886227, 0.247708
    x, y, z = normals[:, 0:1], normals[:, 1:2], normals[:, 2:3]
    E = (c1 * L[8] * (x*x - y*y) + c3 * L[6] * z*z + c4 * L[0] - c5*L[6]
         + 2*c1 * (L[4] * x * y + L[7] * x * z + L[5]*y*z)
         + 2*c2 * (L[3] * x + L[1] * y + L[2] * z))
    return E

def linear_to_srgb(colour):
    return torch.where(colour <= 0.0031308, 12.92*colour, 1.055*colour.clamp(min=0.0031308)**(1/2.4) - 0.055)


def quaternions_to_normal(quat):
    q = F.normalize(quat, dim = -1)
    w,x,y,z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    normal = torch.stack([2*x*z + 2*w*y,
                          2*y*z - 2*w*x,
                          1-2*x*x-2*y*y], dim=-1)
    return normal