import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def load_extension():
    modules = types.ModuleType("modules")
    processing = types.ModuleType("modules.processing")
    processing.StableDiffusionProcessing = type("StableDiffusionProcessing", (), {})
    processing.Processed = type("Processed", (), {})
    shared = types.ModuleType("modules.shared")
    shared.opts = types.SimpleNamespace()
    shared.state = types.SimpleNamespace()
    shared.sd_upscalers = []
    scripts = types.ModuleType("modules.scripts")
    scripts.Script = type("Script", (), {})
    modules.processing, modules.shared, modules.scripts = processing, shared, scripts
    modules.images, modules.devices = types.ModuleType("images"), types.ModuleType("devices")
    stubs = {"modules": modules, "modules.processing": processing, "modules.shared": shared,
             "modules.scripts": scripts, "gradio": types.ModuleType("gradio")}
    path = Path(__file__).resolve().parents[1] / "scripts" / "ultimate-upscale.py"
    spec = importlib.util.spec_from_file_location("ultimate_upscale", path)
    extension = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs):
        spec.loader.exec_module(extension)
    return extension, shared


class UpscalerIndexTest(unittest.TestCase):
    def test_out_of_range_index_explains_how_to_select_current_model(self):
        extension, shared = load_extension()
        shared.sd_upscalers = [types.SimpleNamespace(name="None"), types.SimpleNamespace(name="Lanczos")]
        p = types.SimpleNamespace(width=512, height=512)
        image = types.SimpleNamespace(width=256, height=256)
        with self.assertRaisesRegex(IndexError, r"(?s)2.*2.*upscalers"):
            extension.USDUpscaler(p, image, 2, False, False, 512, 512)

    def test_valid_indices_select_exact_existing_object(self):
        extension, shared = load_extension()
        shared.sd_upscalers = [types.SimpleNamespace(name=name) for name in ("None", "Lanczos", "Model")]
        p = types.SimpleNamespace(width=512, height=512)
        image = types.SimpleNamespace(width=256, height=256)
        for index in (0, 1, 2, -1):
            with self.subTest(index=index):
                result = extension.USDUpscaler(p, image, index, False, False, 512, 512)
                self.assertIs(result.upscaler, shared.sd_upscalers[index])

    def test_empty_list_and_negative_out_of_range_raise_actionable_error(self):
        extension, shared = load_extension()
        p = types.SimpleNamespace(width=512, height=512)
        image = types.SimpleNamespace(width=256, height=256)
        for models, index in (([], 0), ([object()], -2)):
            with self.subTest(index=index):
                shared.sd_upscalers = models
                with self.assertRaises(IndexError) as caught:
                    extension.USDUpscaler(p, image, index, False, False, 512, 512)
                message = str(caught.exception)
                self.assertIn(f"index {index}", message)
                self.assertIn(f"{len(models)} upscalers", message)
                self.assertIn("/sdapi/v1/upscalers", message)
                self.assertIn("UI", message)


if __name__ == "__main__":
    unittest.main()
