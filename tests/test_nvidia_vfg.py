import sys
import unittest
from fractions import Fraction
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
package = ModuleType("vfg_test_package")
package.__path__ = [str(ROOT)]
sys.modules[package.__name__] = package
for name in ("nodes", "utils"):
    module = ModuleType(f"vfg_test_package.{name}")
    module.__path__ = [str(ROOT / name)]
    sys.modules[module.__name__] = module
from vfg_test_package.utils.vfg import output_count, output_rate, source_position

try:
    import comfy_api
except ModuleNotFoundError:
    comfy_api = None
if comfy_api:
    import torch
    from comfy_api.latest import InputImpl, Types
    from vfg_test_package.nodes import nvidia_vfg as node


class Scheduling(unittest.TestCase):
    def test_rates(self):
        for n, src, mode, value, expected, count in [
            (51, Fraction(25, 2), "multiplier", 2, 25, 102),
            (81, Fraction(24), "multiplier", 2, 48, 162),
            (81, Fraction(24), "target_fps", 60, 60, 203),
            (100, Fraction(30000, 1001), "target_fps", 59.94, Fraction(2997, 50), 200),
        ]:
            rate = output_rate(src, mode, value)
            self.assertEqual(rate, expected)
            self.assertEqual(output_count(n, rate / src), count)
        for j in range(102):
            self.assertEqual(source_position(j, Fraction(2), 51), (j // 2, 0 if j == 101 else (j % 2) / 2))
        self.assertEqual(
            [float(source_position(j, Fraction(5, 2), 81)[1]) for j in range(6)], [0, 0.4, 0.8, 0.2, 0.6, 0]
        )

    def test_limits(self):
        for mode, value in [("multiplier", 8.01), ("target_fps", 24), ("target_fps", 201)]:
            with self.assertRaises(ValueError):
                output_rate(Fraction(25), mode, value)
        with self.assertRaises(ValueError):
            output_count(1, Fraction(2))
        self.assertEqual(output_count(1, Fraction(1)), 1)


@unittest.skipUnless(comfy_api, "Requires ComfyUI on PYTHONPATH")
class Hardware(unittest.TestCase):
    def test_missing_sdk_and_unsupported_gpu(self):
        with (
            patch.object(node.platform, "system", return_value="Linux"),
            patch.object(node.platform, "machine", return_value="x86_64"),
            patch.object(torch, "cuda") as cuda,
            patch.dict(sys.modules, {"nvvfx": None}),
        ):
            cuda.is_available.return_value = True
            cuda.get_device_capability.return_value = (8, 6)
            cuda.get_device_name.return_value = "RTX 3090"
            with self.assertRaisesRegex(RuntimeError, "RTX 3090 .*8.6"):
                node._create_vfg(torch.device("cuda:0"), "HIGH", True)
            cuda.get_device_capability.return_value = (8, 9)
            with self.assertRaisesRegex(RuntimeError, "pip install"):
                node._create_vfg(torch.device("cuda:0"), "HIGH", True)


@unittest.skipUnless(comfy_api, "Requires ComfyUI on PYTHONPATH")
class Assembly(unittest.TestCase):
    def setUp(self):
        self.execute = node.NvidiaVFGFrameInterpolation.execute
        self.audio = {"waveform": torch.zeros(1, 1, 10), "sample_rate": 24000}
        self.frames = torch.arange(3, dtype=torch.float32)[:, None, None, None].expand(3, 2, 2, 4) / 2
        self.video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=self.frames, frame_rate=Fraction(24), audio=self.audio, metadata={"a": 1}
            )
        )
        self.manager = MagicMock()
        self.manager.get_torch_device.return_value = torch.device("cpu")
        self.fake = MagicMock()
        self.fake.__enter__.return_value = self.fake
        self.fake.run_at_timestep.side_effect = lambda a, b, t: SimpleNamespace(image=torch.lerp(a, b, t))
        self.enterContext(patch("comfy.model_management", self.manager, create=True))
        self.create = self.enterContext(patch.object(node, "_create_vfg", return_value=self.fake))

    def test_mode_widgets(self):
        mode = node.NvidiaVFGFrameInterpolation.define_schema().inputs[1]
        self.assertIsInstance(mode, node.io.DynamicCombo.Input)
        self.assertEqual(
            [(opt.key, [child.id for child in opt.inputs]) for opt in mode.options],
            [("multiplier", ["multiplier"]), ("target_fps", ["target_fps"])],
        )

    def test_identity(self):
        video = MagicMock()
        video.get_frame_rate.return_value = Fraction(24)
        for mode in ("multiplier", "target_fps"):
            self.assertIs(
                self.execute(video, {"mode": mode, mode: 1 if mode == "multiplier" else 24}, "HIGH", True)[0],
                video,
            )
        video.get_components.assert_not_called()
        self.create.assert_not_called()

    def test_assembly(self):
        node.NvidiaVFGFrameInterpolation.define_schema().validate()
        result = self.execute(self.video, {"mode": "target_fps", "target_fps": 60}, "HIGH", True)[
            0
        ].get_components()
        self.assertIs(result.audio, self.audio)
        self.assertEqual(result.metadata, {"a": 1})
        self.assertIsInstance(result.frame_rate, Fraction)
        self.assertEqual(result.frame_rate, 60)
        self.assertEqual([c.args[2] for c in self.fake.run_at_timestep.call_args_list], [0.4, 0.8, 0.2, 0.6])
        expected = torch.tensor([0, 0.2, 0.4, 0.6, 0.8, 1, 1, 1])[:, None, None, None]
        torch.testing.assert_close(result.images, expected.expand(8, 2, 2, 4))

    def test_separate_alpha(self):
        video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=self.frames[..., :3], alpha=self.frames[..., 3], frame_rate=Fraction(24)
            )
        )
        result = self.execute(video, {"mode": "multiplier", "multiplier": 2}, "LOW", False)[
            0
        ].get_components()
        torch.testing.assert_close(result.alpha, result.images[..., 0])

    def test_guard_and_cancel(self):
        with patch.object(node, "MAX_OUTPUT_BYTES", 1), self.assertRaisesRegex(ValueError, "GiB"):
            self.execute(self.video, {"mode": "multiplier", "multiplier": 2}, "HIGH", True)
        self.create.assert_not_called()
        self.manager.throw_exception_if_processing_interrupted.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            self.execute(self.video, {"mode": "multiplier", "multiplier": 2}, "HIGH", True)
        self.fake.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
