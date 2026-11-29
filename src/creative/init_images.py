"""Resolve catalog init images, with a clear placeholder when Kaggle files are absent."""

import json
from pathlib import Path

from PIL import Image, ImageDraw

from ..config import (
    INIT_INDEX_PATH,
    MARKETING_IMAGE_SIZE,
    PRODUCT_IMAGES_FOLDER,
    VARIATION_FOLDER,
)


def load_init_index(path=INIT_INDEX_PATH):
    """Load the product_id -> catalog image mapping."""
    with open(path, "r", encoding="utf-8") as handle:
        index = json.load(handle)
    if "products" not in index:
        raise ValueError("Init index is missing products")
    return index


def prepare_init(image, size=MARKETING_IMAGE_SIZE):
    """Center-crop and resize an init image to the square size SD expects."""
    image = image.convert("RGB")
    side = min(image.size)
    left = (image.width - side) // 2
    top = (image.height - side) // 2
    cropped = image.crop((left, top, left + side, top + side))
    return cropped.resize((size, size), Image.Resampling.LANCZOS)


def load_image(path, size=MARKETING_IMAGE_SIZE):
    """Open a catalog image as a clean RGB square."""
    with Image.open(path) as image:
        return prepare_init(image, size)


def make_placeholder(product_id, entry, size=MARKETING_IMAGE_SIZE, folder=None):
    """Create a simple catalog card so the module still runs without Kaggle data."""
    folder = Path(folder) if folder is not None else Path(VARIATION_FOLDER) / "init"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{product_id}_init.png"

    color = tuple(entry.get("fallback_color", (230, 230, 230)))
    image = Image.new("RGB", (size, size), color)
    draw = ImageDraw.Draw(image)
    label = entry.get("label", product_id)

    for text, offset, fill in (
        (label, -12, (40, 40, 40)),
        (product_id, 18, (95, 95, 95)),
        ("catalog init placeholder", 52, (120, 120, 120)),
    ):
        box = draw.textbbox((0, 0), text)
        width = box[2] - box[0]
        draw.text(((size - width) // 2, size // 2 + offset), text, fill=fill)

    image.save(path)
    return path


def resolve_init_image(
    product_id,
    index=None,
    images_folder=PRODUCT_IMAGES_FOLDER,
    placeholder_folder=None,
    size=MARKETING_IMAGE_SIZE,
):
    """Prefer a real Fashion Product Images file; fall back to a labeled card."""
    index = index or load_init_index()
    entry = index["products"].get(product_id)
    if entry is None:
        raise ValueError(f"No init image entry for product_id: {product_id}")

    filename = entry["filename"]
    candidates = [
        Path(images_folder) / "images" / filename,
        Path(images_folder) / filename,
        Path(images_folder) / f"{filename}.jpg",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return {"path": candidate, "source": "kaggle", "product_id": product_id}

    path = make_placeholder(product_id, entry, size, placeholder_folder)
    return {"path": path, "source": "placeholder", "product_id": product_id}
