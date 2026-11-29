"""RetailMind AI — Day 17 CLIP multimodal catalog search."""

from .encoder import CLIPEncoder, load_clip_model, normalize
from .index import (
    build_product_index,
    cosine_similarity,
    load_index,
    product_documents,
    search_products,
)
from .service import build_index, main, search

__all__ = [
    "CLIPEncoder",
    "build_index",
    "build_product_index",
    "cosine_similarity",
    "load_clip_model",
    "load_index",
    "main",
    "normalize",
    "product_documents",
    "search",
    "search_products",
]
