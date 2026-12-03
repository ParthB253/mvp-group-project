import unittest
from unittest.mock import patch

import torch

from src import rendering, training
from src.model import initialize_shadow_splats


class ShadowTrainingTests(unittest.TestCase):
    def test_multilight_fit_preserves_diffuse_geometry(self):
        diffuse = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(torch.tensor([[0., 0., 0.], [0., 1., 0.]])),
            "scales": torch.nn.Parameter(torch.zeros(2, 3)),
            "quats": torch.nn.Parameter(torch.tensor([[1., 0., 0., 0.], [0., 1., 0., 0.]])),
            "opacities": torch.nn.Parameter(torch.zeros(2)),
            "albedo": torch.nn.Parameter(torch.zeros(2, 3)),
        })
        camera = torch.eye(4)
        camera[2, 3] = 2.
        shadow, optimizers = initialize_shadow_splats(diffuse, camera[None, :3, 3])
        self.assertEqual(set(optimizers), {"albedo", "radiance_transfers"})
        torch.testing.assert_close(shadow["albedo"], diffuse["albedo"])

        lighting = {"first": torch.zeros(9, 3), "second": torch.zeros(9, 3)}
        lighting["first"][0] = 1. / 0.886227
        lighting["second"][0] = 0.5
        lighting["second"][2] = 0.2
        initial_transfer = shadow["radiance_transfers"].detach().clone()
        initial_lighting = {name: value.clone() for name, value in lighting.items()}

        def rasterize(*args, **kwargs):
            colors = args[4]
            return colors.unsqueeze(1), torch.ones(1, 1, 2, 1), None, None, None, None, {}

        samples = [
            {"camtoworld": camera, "K": torch.eye(3), "image": torch.zeros(1, 2, 3),
             "alpha": torch.ones(1, 2, 1), "env_map_name": name}
            for name in lighting
        ]
        viewmat = torch.linalg.inv(camera).unsqueeze(0)
        K = torch.eye(3).unsqueeze(0)
        with patch.object(rendering, "rasterization_2dgs", side_effect=rasterize), \
                patch.object(training, "DefaultStrategy", side_effect=AssertionError("Geometry must stay fixed")):
            for light in lighting.values():
                diffuse_rgb, *_ = rendering.render_splats(diffuse, viewmat, K, 2, 1, lighting=light)
                shadow_rgb, *_ = rendering.render_splats(shadow, viewmat, K, 2, 1, lighting=light)
                torch.testing.assert_close(diffuse_rgb, shadow_rgb)

            training.train_splats(shadow, optimizers, samples, "cpu", max_steps=2,
                                  lighting=lighting, train_geometry=False, ssim_lambda=0)

        for name in ("means", "scales", "quats", "opacities"):
            self.assertFalse(shadow[name].requires_grad)
            self.assertTrue(torch.equal(shadow[name], diffuse[name]))
        self.assertFalse(torch.equal(shadow["albedo"], diffuse["albedo"]))
        self.assertFalse(torch.equal(shadow["radiance_transfers"], initial_transfer))
        for name, light in lighting.items():
            self.assertTrue(torch.equal(light, initial_lighting[name]))


if __name__ == "__main__":
    unittest.main()
