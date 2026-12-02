"""Collect RetailMind knowledge into one searchable corpus.

Day 18 pulls from two sources:
- the small product catalog and store policies already in the repo
- optional Fashion Product Images ``styles.csv`` metadata from Kaggle

Every document keeps metadata so search results can point back to a source.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ..config import CATALOG_PATH, PRODUCT_STYLES_FILE


def load_policy_documents(catalog_path=CATALOG_PATH):
    """Turn store policies and brand voice into corpus documents."""
    with open(catalog_path, "r", encoding="utf-8") as handle:
        catalog = json.load(handle)

    documents = []
    brand_voice = catalog.get("brand_voice")
    if brand_voice:
        documents.append(
            {
                "doc_id": "brand-voice",
                "source": "policy",
                "kind": "brand_voice",
                "title": "Brand voice",
                "text": f"Brand voice: {brand_voice}",
                "metadata": {"source_file": str(catalog_path)},
            }
        )

    for policy in catalog.get("store_policies", []):
        policy_id = policy.get("id", "policy")
        title = policy.get("title", "Policy")
        text = str(policy.get("text", "")).strip()
        if not text:
            continue
        documents.append(
            {
                "doc_id": f"policy-{policy_id}",
                "source": "policy",
                "kind": "policy",
                "title": title,
                "text": f"{title}. {text}",
                "metadata": {
                    "source_file": str(catalog_path),
                    "policy_id": policy_id,
                },
            }
        )
    return documents


def _product_text(product):
    features = "; ".join(product.get("features", []))
    parts = [
        f"{product.get('name', 'Product')} ({product.get('product_id', 'unknown')}).",
        f"Category: {product.get('category', 'general')}.",
        f"Price: {product.get('price', 'not listed')}.",
        str(product.get("details", "")).strip(),
        f"Features: {features}." if features else "",
    ]
    return " ".join(part for part in parts if part)


def load_product_documents(catalog_path=CATALOG_PATH):
    """Turn catalog products into corpus documents."""
    with open(catalog_path, "r", encoding="utf-8") as handle:
        catalog = json.load(handle)

    documents = []
    for product in catalog.get("products", []):
        product_id = str(product.get("product_id", "unknown"))
        text = _product_text(product)
        if not text:
            continue
        documents.append(
            {
                "doc_id": f"product-{product_id}",
                "source": "product_catalog",
                "kind": "product",
                "title": product.get("name", product_id),
                "text": text,
                "metadata": {
                    "source_file": str(catalog_path),
                    "product_id": product_id,
                    "category": product.get("category", "general"),
                    "price": product.get("price", "not listed"),
                },
            }
        )
    return documents


def load_styles_documents(styles_path=PRODUCT_STYLES_FILE, limit=None):
    """Load optional Kaggle styles.csv rows as product-metadata documents.

    The Kaggle file is not bundled in this repo. When it is absent we return an
    empty list so the knowledge base still works from the checked-in catalog.
    """
    path = Path(styles_path)
    if not path.is_file():
        return []

    documents = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_index, row in enumerate(reader):
            if limit is not None and row_index >= limit:
                break
            style_id = str(row.get("id", "")).strip()
            name = str(row.get("productDisplayName", "")).strip()
            if not style_id or not name:
                continue
            text = (
                f"Fashion catalog item {style_id}: {name}. "
                f"Gender: {row.get('gender', 'unknown')}. "
                f"Master category: {row.get('masterCategory', 'unknown')}. "
                f"Sub category: {row.get('subCategory', 'unknown')}. "
                f"Article type: {row.get('articleType', 'unknown')}. "
                f"Base colour: {row.get('baseColour', 'unknown')}. "
                f"Season: {row.get('season', 'unknown')}. "
                f"Usage: {row.get('usage', 'unknown')}. "
                f"Year: {row.get('year', 'unknown')}."
            )
            documents.append(
                {
                    "doc_id": f"style-{style_id}",
                    "source": "fashion_styles",
                    "kind": "fashion_product",
                    "title": name,
                    "text": " ".join(text.split()),
                    "metadata": {
                        "source_file": str(path),
                        "style_id": style_id,
                        "article_type": row.get("articleType", ""),
                        "base_colour": row.get("baseColour", ""),
                        "category": row.get("masterCategory", ""),
                    },
                }
            )
    return documents


def build_corpus(catalog_path=CATALOG_PATH, styles_path=PRODUCT_STYLES_FILE, styles_limit=None):
    """Build the full knowledge corpus used by the Day 18 vector index."""
    documents = []
    documents.extend(load_product_documents(catalog_path=catalog_path))
    documents.extend(load_policy_documents(catalog_path=catalog_path))
    documents.extend(load_styles_documents(styles_path=styles_path, limit=styles_limit))
    return documents
