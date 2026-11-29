"""Assemble interpolated keyframes into a short GIF promo clip with Pillow."""

from pathlib import Path

from PIL import Image

from ..config import CLIP_FRAME_DURATION_MS, CLIP_STEPS_PER_PAIR, PROMO_FOLDER
from .init_images import load_image


def interpolate_pair(first, second, steps):
    """Create blended frames between two keyframes, excluding the second one."""
    first = first.convert("RGB")
    second = second.convert("RGB")
    steps = max(2, int(steps))
    frames = [first]
    for index in range(1, steps):
        frames.append(Image.blend(first, second, index / steps))
    return frames


def interpolate_sequence(images, steps_per_pair=CLIP_STEPS_PER_PAIR):
    """Chain pairwise blends into one smooth frame sequence."""
    images = [image.convert("RGB") for image in images]
    if len(images) < 2:
        return images

    frames = []
    for index in range(len(images) - 1):
        pair = interpolate_pair(images[index], images[index + 1], steps_per_pair)
        frames.extend(pair[1:] if index else pair)
    frames.append(images[-1])
    return frames


def build_clip(frames, output_path, duration_ms=CLIP_FRAME_DURATION_MS, loop=0):
    """Save an animated GIF; no video encoder outside diffusers' Pillow dependency."""
    frames = [frame.convert("RGB") for frame in frames]
    if not frames:
        raise ValueError("A promo clip needs at least one frame")

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=loop,
        disposal=2,
    )
    return path


class PromoClipBuilder:
    """Turn curated variation files into a short, replayable promo clip."""

    def __init__(self, output_folder=PROMO_FOLDER):
        self.output_folder = Path(output_folder)

    def build(
        self,
        records,
        output_path=None,
        steps_per_pair=CLIP_STEPS_PER_PAIR,
        duration_ms=CLIP_FRAME_DURATION_MS,
    ):
        """Load selected variation images, interpolate them and save the clip."""
        if len(records) < 2:
            raise ValueError("A promo clip needs at least two selected images")

        images = [load_image(record["output"]) for record in records]
        frames = interpolate_sequence(images, steps_per_pair)
        path = Path(output_path) if output_path else self.output_folder / "hero_promo.gif"
        build_clip(frames, path, duration_ms=duration_ms)

        return {
            "output": str(path),
            "frame_count": len(frames),
            "duration_ms": duration_ms,
            "steps_per_pair": steps_per_pair,
            "sources": [record["output"] for record in records],
            "seeds": [record["seed"] for record in records],
        }
