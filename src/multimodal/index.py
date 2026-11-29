"""Build and query a small CLIP index over the RetailMind catalog."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..assistant.data import catalog_documents, load_catalog
from ..config import (
    CATALOG_PATH,
    CLIP_INDEX_PATH,
    PRODUCT_IMAGES_FOLDER,
    SEARCH_RESULT_LIMIT,
)
from ..creative.init_images import resolve_init_image
from .encoder import CLIPEncoder, normalize


def product_documents(catalog):
    """Keep only product snippets; policies are text-only support material."""
    return [
        document
        for document in catalog_documents(catalog)
        if document.get("product_id") is not None
    ]


def build_product_index(
    catalog_path=CATALOG_PATH,
    index_path=CLIP_INDEX_PATH,
    encoder=None,
    images_folder=PRODUCT_IMAGES_FOLDER,
):
    """Embed catalog text and product images into one searchable index."""
    encoder = encoder or CLIPEncoder()
    catalog = load_catalog(catalog_path)
    documents = product_documents(catalog)
    products_by_id = {
        product["product_id"]: product for product in catalog["products"]
    }

    text_vectors = encoder.embed_text([document["text"] for document in documents])
    inits = [
        resolve_init_image(
            document["product_id"],
            images_folder=images_folder,
        )
        for document in documents
    ]
    image_vectors = encoder.embed_image([init["path"] for init in inits])

    products = []
    for document, init, text_vector, image_vector in zip(
        documents, inits, text_vectors, image_vectors
    ):
        product = products_by_id[document["product_id"]]
        products.append(
            {
                "product_id": document["product_id"],
                "name": product["name"],
                "category": product.get("category", "general"),
                "price": product.get("price", "not listed"),
                "text": document["text"],
                "image_path": str(init["path"]),
                "image_source": init["source"],
                "text_vector": np.asarray(text_vector, dtype=np.float32).tolist(),
                "image_vector": np.asarray(image_vector, dtype=np.float32).tolist(),
                "vector": normalize(
                    np.asarray(text_vector, dtype=np.float32)
                    + np.asarray(image_vector, dtype=np.float32)
                ).tolist(),
            }
        )

    artifact = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Day 14 catalog text + Day 16 catalog images",
        "model": encoder.model_name,
        "products": products,
    }
    if index_path is not None:
        path = Path(index_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2)
    return artifact


def load_index(path=CLIP_INDEX_PATH):
    """Load a saved CLIP product index."""
    index_file = Path(path)
    if not index_file.is_file():
        raise FileNotFoundError(
            f"CLIP index not found: {index_file}. Run: python -m src.multimodal build"
        )
    with open(index_file, "r", encoding="utf-8") as handle:
        return json.load(handle)


def cosine_similarity(left, right):
    """Return cosine similarity between two vectors."""
    return float(np.dot(normalize(left), normalize(right)))


def search_products(
    query_text=None,
    query_image=None,
    index_path=CLIP_INDEX_PATH,
    limit=SEARCH_RESULT_LIMIT,
    encoder=None,
    blend=0.5,
):
    """Search by text, image, or both using CLIP's shared embedding space."""
    if not query_text and not query_image:
        raise ValueError("Search needs query_text, query_image, or both")
    encoder = encoder or CLIPEncoder()
    artifact = load_index(index_path)

    if query_text and query_image:
        text_vector = encoder.embed_text([query_text])[0]
        image_vector = encoder.embed_image([query_image])[0]
        query_vector = normalize(blend * text_vector + (1 - blend) * image_vector)
        field = "vector"
        mode = "text+image"
    elif query_text:
        query_vector = encoder.embed_text([query_text])[0]
        field = "text_vector"
        mode = "text"
    else:
        query_vector = encoder.embed_image([query_image])[0]
        field = "image_vector"
        mode = "image"

    results = []
    for product in artifact["products"]:
        result = {
            key: product.get(key)
            for key in ("product_id", "name", "category", "price", "image_source")
        }
        result["score"] = round(cosine_similarity(query_vector, product[field]), 4)
        results.append(result)

    results.sort(key=lambda item: item["score"], reverse=True)
    selected = results[:limit] if limit else results
    for rank, result in enumerate(selected, 1):
        result["rank"] = rank
    return {
        "mode": mode,
        "query_text": query_text,
        "query_image": str(query_image) if query_image else None,
        "model": artifact.get("model"),
        "results": selected,
    }
