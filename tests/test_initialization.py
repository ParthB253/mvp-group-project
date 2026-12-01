import unittest

import torch

from src.initialization import initial_gaussian_scales


class InitialScaleTests(unittest.TestCase):
    def test_isolated_point_cannot_create_giant_splat(self):
        points = torch.tensor([[float(x), float(y), 0.0]
                               for x in range(4) for y in range(4)]
                              + [[1000.0, 1000.0, 1000.0]])
        scales = initial_gaussian_scales(points)
        self.assertTrue(torch.isfinite(scales).all())
        self.assertGreater(scales.min().item(), 0)
        self.assertLessEqual(scales.max().item(), 5 * scales.median().item() + 1e-6)

    def test_duplicate_points_have_positive_scale(self):
        scales = initial_gaussian_scales(torch.zeros(4, 3))
        self.assertGreater(scales.min().item(), 0)


if __name__ == '__main__':
    unittest.main()
