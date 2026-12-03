import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from src import training


class TrainingSettingsTests(unittest.TestCase):
    def test_geometry_training_settings(self):
        splats = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(torch.zeros(1, 3)),
            "sh0": torch.nn.Parameter(torch.zeros(1, 1, 3)),
            "shN": torch.nn.Parameter(torch.zeros(1, 8, 3)),
        })
        optimizers = {"means": torch.optim.Adam([splats["means"]], lr=0.01)}
        alpha = torch.tensor([[[[0.], [1.]]]])
        sample = {
            "camtoworld": torch.eye(4), "K": torch.eye(3),
            "image": torch.zeros(1, 2, 3), "alpha": alpha[0],
        }
        render_settings = []
        backgrounds = []

        def render(*args, **kwargs):
            render_settings.append(kwargs)
            rgb = splats["means"].sigmoid().reshape(1, 1, 1, 3) * alpha
            normals = torch.ones_like(rgb)
            depth_normals = normals[0]
            distortion = splats["means"].square().mean()
            return rgb, alpha, normals, depth_normals, distortion, None, {}

        def ssim(target, pred):
            torch.testing.assert_close(target[..., 0], pred[..., 0])
            backgrounds.append(target[..., 0].detach())
            return 1 - (target - pred).square().mean()

        metric = MagicMock(side_effect=ssim)
        metric.to.return_value = metric
        fake_metrics = SimpleNamespace(StructuralSimilarityIndexMeasure=MagicMock(return_value=metric))
        torch.manual_seed(42)
        with patch.dict("sys.modules", {"torchmetrics.image": fake_metrics}), \
                patch.object(training, "DefaultStrategy") as strategy, \
                patch.object(training, "render_splats", side_effect=render):
            training.train_splats(splats, optimizers, [sample], "cpu", max_steps=20,
                                  scene_scale=3.5)

        strategy.return_value.initialize_state.assert_called_once_with(scene_scale=3.5)
        self.assertEqual(strategy.call_args.kwargs["refine_stop_iter"], 10)
        self.assertAlmostEqual(optimizers["means"].param_groups[0]["lr"], 0.0001)
        self.assertEqual([x["sh_degree"] for x in render_settings[:3]], [0, 1, 2])
        self.assertFalse(render_settings[1]["distloss"])
        self.assertTrue(render_settings[2]["distloss"])
        self.assertEqual(render_settings[2]["render_mode"], "RGB+D")
        self.assertEqual(metric.call_count, 20)
        self.assertFalse(torch.equal(backgrounds[0], backgrounds[1]))


if __name__ == "__main__":
    unittest.main()
