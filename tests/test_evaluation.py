import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src import evaluation


class EvaluationTests(unittest.TestCase):
    def test_raw_and_aligned_relighting(self):
        alpha = torch.ones(2, 2, 1)
        normal = torch.tensor([0., 0., 1.]).expand(2, 2, 3)
        gt = torch.full((2, 2, 3), 0.4)
        view = {"alpha": alpha, "normal": normal, "image": gt * 255,
                "albedo": gt * 255, "rgba_images": {"capture": gt * 255, "heldout": gt * 255}}
        lights = {"capture": torch.ones(9, 3), "heldout": torch.zeros(9, 3)}

        def render(splats, view_data, lighting=None, albedo_only=False, scale_albedo=None):
            rgb = torch.full((2, 2, 3), 0.2)
            if scale_albedo is not None:
                rgb = rgb * scale_albedo
            return rgb, alpha, normal

        def metrics(gt_rgb, pred_rgb):
            mse = (gt_rgb - pred_rgb).square().mean().item()
            return {"psnr": evaluation.psnr(mse), "ssim": 1 - mse,
                    "lpips_alex": mse, "lpips_vgg": mse}

        splats = {"means": torch.zeros(1, 3), "albedo": torch.zeros(1, 3)}
        with tempfile.TemporaryDirectory() as output, patch.object(evaluation, "render_view", side_effect=render):
            result = evaluation.evaluate_model("diffuse", splats, [view, view], metrics, output,
                                               capture_lighting=lights["capture"], lighting_maps=lights,
                                               held_out_lights=["heldout"])
            saved = json.loads((Path(output) / "diffuse.json").read_text())

        self.assertEqual(saved, result)
        torch.testing.assert_close(torch.tensor(result["albedo"]["ratio"]), torch.full((3,), 2.0))
        self.assertGreater(result["albedo"]["psnr_tint_corrected"], result["albedo"]["psnr_original"])
        relighting = result["relighting"]
        self.assertGreater(relighting["tint_corrected_unseen_lighting_scores"]["psnr"],
                           relighting["unseen_lighting_scores"]["psnr"])
        self.assertEqual(len(relighting["per_light"]["heldout"]["per_view"]["psnr"]), 2)
        summary = evaluation.summary_table({"diffuse": result})
        self.assertEqual(len(summary), 1)
        self.assertEqual(len(evaluation.relighting_table({"diffuse": result})), 2)


if __name__ == "__main__":
    unittest.main()
