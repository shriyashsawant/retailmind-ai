import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from src.creative import (
    PromoClipBuilder,
    VariationGenerator,
    build_campaign_set,
    build_clip,
    build_contact_sheet,
    build_promo_clip,
    generate_variations,
    interpolate_sequence,
    load_image,
    load_init_index,
    main,
    prepare_init,
    resolve_init_image,
)
from src.creative.prompts import build_prompt_library


class FakeImage:
    def save(self, path):
        Image.new("RGB", (64, 64), (200, 120, 60)).save(path)


class FakeImg2ImgPipeline:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(images=[FakeImage()])


class WritingVariationGenerator:
    def __init__(self, output_folder=None, **kwargs):
        self.output_folder = Path(output_folder)
        self.output_folder.mkdir(parents=True, exist_ok=True)
        self.calls = []

    def generate(self, spec, init, strength, guidance_scale=None, seed=None, **kwargs):
        guidance = spec["guidance_scale"] if guidance_scale is None else guidance_scale
        seed_value = spec["seed"] if seed is None else seed
        filename = (
            f"{spec['product_id']}_{spec['style']}_s{strength:g}_g{guidance:g}_seed{seed_value}.png"
        )
        path = self.output_folder / filename
        Image.new("RGB", (128, 128), (180, 180, 220)).save(path)
        self.calls.append((spec["product_id"], strength, guidance, seed_value))
        return {
            "product_id": spec["product_id"],
            "product_name": spec["product_name"],
            "style": spec["style"],
            "prompt": spec["prompt"],
            "negative_prompt": spec["negative_prompt"],
            "steps": spec["steps"],
            "width": spec["width"],
            "height": spec["height"],
            "seed": seed_value,
            "strength": strength,
            "guidance_scale": guidance,
            "output": str(path),
        }


class InitImageTests(unittest.TestCase):
    def test_index_has_three_products_and_placeholder_fallback(self):
        index = load_init_index()
        self.assertEqual(set(index["products"]), {"RM-AUDIO-01", "RM-HOME-02", "RM-FIT-03"})
        with tempfile.TemporaryDirectory() as tmp:
            result = resolve_init_image(
                "RM-HOME-02",
                index=index,
                images_folder=Path(tmp) / "missing",
                placeholder_folder=Path(tmp) / "init",
            )
            self.assertEqual(result["source"], "placeholder")
            self.assertEqual(load_image(result["path"]).size, (512, 512))

    def test_real_catalog_image_is_preferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            images = Path(tmp) / "images"
            images.mkdir()
            real = images / "RM-AUDIO-01.jpg"
            Image.new("RGB", (300, 600), (30, 60, 90)).save(real)
            result = resolve_init_image(
                "RM-AUDIO-01",
                index=load_init_index(),
                images_folder=tmp,
                placeholder_folder=Path(tmp) / "init",
            )
            self.assertEqual(result["source"], "kaggle")
            self.assertEqual(result["path"], real)

    def test_prepare_init_center_crops_to_square(self):
        image = Image.new("RGB", (600, 300), (40, 80, 120))
        prepared = prepare_init(image, 256)
        self.assertEqual(prepared.size, (256, 256))
        self.assertEqual(prepared.getpixel((128, 128)), (40, 80, 120))


class VariationTests(unittest.TestCase):
    def setUp(self):
        self.spec = build_prompt_library(load_catalog_fixture(), styles=("catalog",))[0]

    def test_generate_passes_controls_and_saves(self):
        pipeline = FakeImg2ImgPipeline()
        seen = []

        def fake_seed(seed, device):
            seen.append((seed, device))
            return object()

        with tempfile.TemporaryDirectory() as tmp:
            init_path = Path(tmp) / "init.png"
            Image.new("RGB", (256, 256), (10, 20, 30)).save(init_path)
            creative = VariationGenerator(
                pipeline=pipeline, output_folder=tmp, device="cpu"
            )
            record = creative.generate(
                self.spec,
                {"path": init_path, "source": "kaggle"},
                strength=0.35,
                guidance_scale=5.0,
                seed=777,
                generator_factory=fake_seed,
            )
            self.assertTrue(Path(record["output"]).exists())

        call = pipeline.calls[0]
        self.assertEqual(call["prompt"], self.spec["prompt"])
        self.assertEqual(call["negative_prompt"], self.spec["negative_prompt"])
        self.assertEqual(call["strength"], 0.35)
        self.assertEqual(call["guidance_scale"], 5.0)
        self.assertEqual(call["num_inference_steps"], self.spec["steps"])
        self.assertEqual(seen, [(777, "cpu")])
        self.assertEqual(record["init_source"], "kaggle")

    def test_sweep_creates_nine_variations_and_contact_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            init_path = Path(tmp) / "init.png"
            Image.new("RGB", (256, 256), (90, 90, 90)).save(init_path)
            creative = VariationGenerator(
                pipeline=FakeImg2ImgPipeline(), output_folder=tmp, device="cpu"
            )
            records = creative.sweep(
                self.spec,
                {"path": init_path, "source": "placeholder"},
                strengths=(0.35, 0.55, 0.75),
                guidances=(5.0, 7.5, 10.0),
                generator_factory=lambda seed, device: object(),
            )
            contact = build_contact_sheet(records, Path(tmp) / "sheet.png")
            self.assertEqual(len(records), 9)
            self.assertEqual(len({record["output"] for record in records}), 9)
            self.assertEqual({record["seed"] for record in records}, {101})
            self.assertTrue(contact.exists())
            self.assertGreater(contact.stat().st_size, 0)


class VideoTests(unittest.TestCase):
    def test_interpolate_sequence_frame_count(self):
        images = [Image.new("RGB", (32, 32), color) for color in ((20, 0, 0), (0, 20, 0), (0, 0, 20))]
        frames = interpolate_sequence(images, steps_per_pair=3)
        self.assertEqual(len(frames), 6)

    def test_build_clip_writes_playable_gif(self):
        frames = [Image.new("RGB", (32, 32), color) for color in ((255, 0, 0), (0, 255, 0))]
        with tempfile.TemporaryDirectory() as tmp:
            path = build_clip(frames, Path(tmp) / "clip.gif", duration_ms=100)
            with Image.open(path) as gif:
                self.assertEqual(gif.n_frames, 2)
                self.assertEqual(gif.info["duration"], 100)

    def test_promo_clip_builder_uses_selected_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = []
            for index, color in enumerate(((200, 30, 30), (30, 200, 30))):
                path = Path(tmp) / f"asset_{index}.png"
                Image.new("RGB", (128, 128), color).save(path)
                records.append({"output": str(path), "seed": 100 + index})
            clip = PromoClipBuilder(output_folder=tmp).build(records, steps_per_pair=2)
            self.assertEqual(clip["frame_count"], 3)
            self.assertEqual(clip["seeds"], [100, 101])
            self.assertTrue(Path(clip["output"]).exists())


class CurationTests(unittest.TestCase):
    def test_build_campaign_set_selects_approved_files(self):
        names = [
            "RM-AUDIO-01_catalog_s0.55_g7.5_seed101.png",
            "RM-HOME-02_lifestyle_s0.55_g7.5_seed213.png",
            "RM-FIT-03_social_s0.55_g7.5_seed326.png",
        ]
        manifest = {
            "assets": [{"output": f"reports/variations/{name}", "seed": 1} for name in names],
            "clip": {"output": "reports/promos/hero_promo.gif"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "campaign.json"
            artifact = build_campaign_set(manifest, output_path=output)
            with open(output, encoding="utf-8") as handle:
                saved = json.load(handle)
        self.assertEqual([Path(item["output"]).name for item in artifact["variations"]], names)
        self.assertEqual(saved["clip"]["output"], "reports/promos/hero_promo.gif")


class ServiceTests(unittest.TestCase):
    def test_generate_variations_writes_manifest_and_contact_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            artifact = generate_variations(
                product_id="RM-AUDIO-01",
                style="catalog",
                strengths=(0.35, 0.55),
                guidances=(5.0, 7.5, 10.0),
                images_folder=Path(tmp) / "missing",
                output_folder=tmp,
                manifest_path=manifest,
                generator=WritingVariationGenerator(output_folder=tmp),
            )
            with open(manifest, encoding="utf-8") as handle:
                saved = json.load(handle)
            self.assertTrue(Path(artifact["contact_sheet"]).exists())
        self.assertEqual(len(artifact["assets"]), 6)
        self.assertEqual(len(saved["assets"]), 6)

    def test_build_promo_clip_updates_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            records = []
            for index, color in enumerate(((10, 100, 200), (200, 100, 10), (100, 200, 10))):
                path = Path(tmp) / f"RM-AUDIO-01_catalog_s0.55_g7.5_seed{100 + index}.png"
                Image.new("RGB", (128, 128), color).save(path)
                records.append({"output": str(path), "seed": 100 + index})
            manifest = Path(tmp) / "manifest.json"
            with open(manifest, "w", encoding="utf-8") as handle:
                json.dump({"assets": records}, handle)
            clip = build_promo_clip(
                manifest_path=manifest,
                selection=[Path(record["output"]).name for record in records[:2]],
                output_path=Path(tmp) / "clip.gif",
                builder=PromoClipBuilder(output_folder=tmp),
                steps_per_pair=2,
            )
            with open(manifest, encoding="utf-8") as handle:
                saved = json.load(handle)
        self.assertEqual(clip["frame_count"], 3)
        self.assertEqual(saved["clip"]["output"], clip["output"])

    def test_cli_variations_dry_run_does_not_load_model(self):
        buffer = io.StringIO()
        with patch(
            "src.creative.service.VariationGenerator", side_effect=AssertionError
        ), redirect_stdout(buffer):
            code = main(["variations", "--dry-run", "--product", "RM-AUDIO-01"])
        output = buffer.getvalue()
        self.assertEqual(code, 0)
        self.assertIn("init placeholder", output)
        self.assertIn("Sweep: 3 strengths x 3 guidances", output)
        self.assertIn("Dry run only", output)

    def test_cli_curate_builds_campaign_set(self):
        names = [
            "RM-AUDIO-01_catalog_s0.55_g7.5_seed101.png",
            "RM-HOME-02_lifestyle_s0.55_g7.5_seed213.png",
            "RM-FIT-03_social_s0.55_g7.5_seed326.png",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest_data = {
                "assets": [{"output": f"reports/variations/{name}", "seed": 1} for name in names],
                "clip": {"output": "reports/promos/hero_promo.gif"},
            }
            with open(manifest, "w", encoding="utf-8") as handle:
                json.dump(manifest_data, handle)
            output = Path(tmp) / "campaign.json"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = main(
                    ["curate", "--manifest", str(manifest), "--output", str(output)]
                )
            self.assertTrue(output.exists())
        self.assertEqual(code, 0)
        self.assertIn("Curated 3 variations", buffer.getvalue())


def load_catalog_fixture():
    with open("data/raw/product_catalog.json", encoding="utf-8") as handle:
        return json.load(handle)


if __name__ == "__main__":
    unittest.main()
