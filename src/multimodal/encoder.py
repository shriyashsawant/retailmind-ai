"""CLIP text and image encoding into one shared vector space."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..config import CLIP_MODEL


def load_clip_model(model_name=CLIP_MODEL, device="cpu"):
    """Load the Hugging Face CLIP model and processor on first use."""
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Day 17 needs transformers. Install with: pip install transformers"
        ) from exc

    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    if hasattr(model, "eval"):
        model.eval()
    return model, processor


def as_matrix(features):
    """Convert torch features or plain arrays to a 2-D numpy matrix."""
    if hasattr(features, "detach"):
        features = features.detach().cpu().numpy()
    array = np.asarray(features, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return array


def normalize(vector):
    """Length-normalize vectors so cosine similarity is a dot product."""
    array = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norm, 1e-12)


class CLIPEncoder:
    """Encode product text and images with the same CLIP checkpoint."""

    def __init__(
        self,
        model=None,
        processor=None,
        model_name=CLIP_MODEL,
        device="cpu",
        model_factory=None,
    ):
        self.model_name = model_name
        self.device = device
        self.model = model
        self.processor = processor
        self.model_factory = model_factory

    @property
    def active_model(self):
        if self.model is None:
            if self.model_factory is not None:
                self.model, self.processor = self.model_factory()
            else:
                self.model, self.processor = load_clip_model(
                    self.model_name, self.device
                )
        return self.model

    @property
    def active_processor(self):
        self.active_model
        return self.processor

    def embed_text(self, texts):
        """Embed a list of product descriptions."""
        texts = [str(text) for text in texts]
        if not texts:
            raise ValueError("CLIP text encoding needs at least one string")
        inputs = self.active_processor(
            text=texts, return_tensors="pt", padding=True, truncation=True
        )
        features = self.active_model.get_text_features(**inputs)
        return normalize(as_matrix(features))

    def embed_image(self, images):
        """Embed image paths or PIL images."""
        loaded = []
        for item in images:
            if isinstance(item, (str, Path)):
                with Image.open(item) as image:
                    loaded.append(image.convert("RGB"))
            else:
                loaded.append(item.convert("RGB"))
        if not loaded:
            raise ValueError("CLIP image encoding needs at least one image")
        inputs = self.active_processor(images=loaded, return_tensors="pt")
        features = self.active_model.get_image_features(**inputs)
        return normalize(as_matrix(features))
