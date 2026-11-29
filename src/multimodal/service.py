"""Catalog search CLI backed by CLIP embeddings."""

import argparse
from pathlib import Path

from ..config import CATALOG_PATH, CLIP_INDEX_PATH, SEARCH_RESULT_LIMIT
from .index import build_product_index, search_products


def build_index(
    index_path=CLIP_INDEX_PATH,
    catalog_path=CATALOG_PATH,
    encoder=None,
    images_folder=None,
):
    """Build the CLIP catalog index from product text and images."""
    kwargs = {}
    if images_folder is not None:
        kwargs["images_folder"] = images_folder
    return build_product_index(
        catalog_path=catalog_path,
        index_path=index_path,
        encoder=encoder,
        **kwargs,
    )


def search(
    query_text=None,
    query_image=None,
    index_path=CLIP_INDEX_PATH,
    limit=SEARCH_RESULT_LIMIT,
    encoder=None,
    build=False,
    catalog_path=CATALOG_PATH,
):
    """Ensure an index exists, then run a CLIP product search."""
    if build or not Path(index_path).is_file():
        build_index(
            index_path=index_path,
            catalog_path=catalog_path,
            encoder=encoder,
        )
    return search_products(
        query_text=query_text,
        query_image=query_image,
        index_path=index_path,
        limit=limit,
        encoder=encoder,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="RetailMind CLIP catalog search")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="Build product embeddings")
    build_parser.add_argument("--index", default=str(CLIP_INDEX_PATH))
    build_parser.add_argument("--catalog", default=str(CATALOG_PATH))
    build_parser.add_argument("--images-folder")

    search_parser = subparsers.add_parser("search", help="Search by text and/or image")
    search_parser.add_argument("query", nargs="?")
    search_parser.add_argument("--image")
    search_parser.add_argument("--index", default=str(CLIP_INDEX_PATH))
    search_parser.add_argument("--limit", type=int, default=SEARCH_RESULT_LIMIT)
    search_parser.add_argument("--build", action="store_true")

    args = parser.parse_args(argv)
    if args.command == "build":
        artifact = build_index(
            index_path=args.index,
            catalog_path=args.catalog,
            images_folder=args.images_folder,
        )
        print(f"Indexed {len(artifact['products'])} products -> {args.index}")
        return 0

    if not args.query and not args.image:
        parser.error("search needs a text query, --image, or both")

    result = search(
        query_text=args.query,
        query_image=args.image,
        index_path=args.index,
        limit=args.limit,
        build=args.build,
    )
    print(f"mode: {result['mode']}")
    for item in result["results"]:
        print(
            f"{item['rank']}. {item['product_id']} {item['name']} "
            f"| score {item['score']:.4f} | {item['image_source']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
