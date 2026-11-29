"""Controlled img2img variations from catalog init images."""

import math
from pathlib import Path

from PIL import Image, ImageDraw

from ..config import MARKETING_MODEL, VARIATION_FOLDER
from .generator import make_generator, select_device
from .init_images import load_image, prepare_init

_PIPELINE = None
_PIPELINE_KEY = None


def load_img2img_pipeline(model=MARKETING_MODEL, device=None):
    """Load and cache StableDiffusionImg2ImgPipeline on first real use."""
    global _PIPELINE, _PIPELINE_KEY
    device = select_device(device)
    key = (model, device)
    if _PIPELINE is not None and _PIPELINE_KEY == key:
        return _PIPELINE

    try:
        import torch
        from diffusers import StableDiffusionImg2ImgPipeline
    except ImportError as exc:
        raise RuntimeError(
            "Day 16 needs diffusers and torch. Install with: pip install diffusers"
        ) from exc

    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(model, torch_dtype=dtype)
    _PIPELINE = pipeline.to(device)
    _PIPELINE_KEY = key
    return _PIPELINE


class VariationGenerator:
    """Generate and sweep img2img variations from one catalog image."""

    def __init__(
        self,
        pipeline=None,
        model=MARKETING_MODEL,
        device=None,
        output_folder=VARIATION_FOLDER,
        pipeline_factory=None,
    ):
        self.model = model
        self.device = select_device(device)
        self.output_folder = Path(output_folder)
        self.pipeline = pipeline
        self.pipeline_factory = pipeline_factory

    @property
    def active_pipeline(self):
        if self.pipeline is None:
            if self.pipeline_factory is not None:
                self.pipeline = self.pipeline_factory()
            else:
                self.pipeline = load_img2img_pipeline(self.model, self.device)
        return self.pipeline

    def generate(
        self,
        spec,
        init,
        strength=0.55,
        guidance_scale=None,
        seed=None,
        generator_factory=make_generator,
    ):
        """Render one variation; strength controls how far it moves from the init."""
        if isinstance(init, dict):
            init_path = Path(init["path"])
            init_source = init["source"]
        else:
            init_path = Path(init)
            init_source = "provided"

        seed = spec["seed"] if seed is None else int(seed)
        guidance = (
            spec["guidance_scale"] if guidance_scale is None else float(guidance_scale)
        )
        image = load_image(init_path, spec.get("width", 512))
        filename = (
            f"{spec['product_id']}_{spec['style']}_s{strength:g}_g{guidance:g}_seed{seed}.png"
        )
        path = self.output_folder / filename
        generator = generator_factory(seed, self.device)

        result = self.active_pipeline(
            prompt=spec["prompt"],
            negative_prompt=spec["negative_prompt"],
            image=image,
            strength=float(strength),
            guidance_scale=guidance,
            num_inference_steps=spec["steps"],
            generator=generator,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        result.images[0].save(path)

        keys = (
            "product_id",
            "product_name",
            "style",
            "prompt",
            "negative_prompt",
            "steps",
            "width",
            "height",
        )
        record = {key: spec[key] for key in keys}
        record.update(
            {
                "seed": seed,
                "strength": float(strength),
                "guidance_scale": guidance,
                "init_path": str(init_path),
                "init_source": init_source,
                "model": self.model,
                "device": self.device,
                "output": str(path),
            }
        )
        return record

    def sweep(self, spec, init, strengths, guidances, generator_factory=make_generator):
        """Sweep strength x guidance so the trade-off can be compared visibly."""
        records = []
        for strength in strengths:
            for guidance in guidances:
                records.append(
                    self.generate(
                        spec,
                        init,
                        strength=strength,
                        guidance_scale=guidance,
                        generator_factory=generator_factory,
                    )
                )
        return records


def build_contact_sheet(records, output_path, columns=3, thumb_size=220):
    """Lay out variations with their filenames for quick human curation."""
    rows = math.ceil(len(records) / columns)
    cell_height = thumb_size + 24
    sheet = Image.new("RGB", (columns * thumb_size, rows * cell_height), "white")
    draw = ImageDraw.Draw(sheet)

    for index, record in enumerate(records):
        with Image.open(record["output"]) as image:
            thumbnail = prepare_init(image, thumb_size)
        x = (index % columns) * thumb_size
        y = (index // columns) * cell_height
        sheet.paste(thumbnail, (x, y))
        label = Path(record["output"]).stem[:34]
        draw.text((x + 4, y + thumb_size + 4), label, fill=(35, 35, 35))

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path
