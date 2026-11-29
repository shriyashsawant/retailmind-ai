"""Public API and CLI for the Day 15/16 creative modules."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from ..assistant.data import load_catalog
from ..config import (
    CAMPAIGN_SELECTIONS_PATH,
    CAMPAIGN_SET_PATH,
    CATALOG_PATH,
    GUIDANCE_SWEEP,
    MARKETING_MANIFEST_PATH,
    MARKETING_MODEL,
    MARKETING_OUTPUT_FOLDER,
    MARKETING_STYLES,
    PRODUCT_IMAGES_FOLDER,
    PROMPT_LIBRARY_PATH,
    STRENGTH_SWEEP,
    VARIATION_FOLDER,
    VARIATION_MANIFEST_PATH,
)
from .curation import build_campaign_set
from .generator import MarketingImageGenerator
from .init_images import load_init_index, resolve_init_image
from .prompts import build_prompt_library
from .variations import VariationGenerator, build_contact_sheet
from .video import PromoClipBuilder


def _selected_products(catalog, product_id):
    if product_id is None:
        return catalog["products"]
    products = [p for p in catalog["products"] if p["product_id"] == product_id]
    if not products:
        raise ValueError(f"Unknown product_id: {product_id}")
    return products


def _save_json(artifact, path):
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(artifact, handle, indent=2)


def _load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _float_list(value):
    if not value:
        return None
    return [float(item.strip()) for item in value.split(",")]


def prompt_library(
    catalog_path=CATALOG_PATH,
    output_path=None,
    product_id=None,
    style=None,
):
    """Build the prompt library from product metadata without loading the model."""
    catalog = load_catalog(catalog_path)
    _selected_products(catalog, product_id)
    specs = build_prompt_library(catalog, styles=(style,) if style else None)
    if product_id is not None:
        specs = [spec for spec in specs if spec["product_id"] == product_id]

    artifact = {
        "source": "product_catalog.json",
        "model": MARKETING_MODEL,
        "prompts": specs,
    }
    _save_json(artifact, output_path)
    return artifact


def generate_asset(
    product_id=None,
    style=None,
    all_styles=False,
    seed=None,
    catalog_path=CATALOG_PATH,
    output_folder=MARKETING_OUTPUT_FOLDER,
    manifest_path=MARKETING_MANIFEST_PATH,
    model=MARKETING_MODEL,
    device=None,
    generator=None,
):
    """Generate one product/style asset, or the whole library."""
    catalog = load_catalog(catalog_path)
    _selected_products(catalog, product_id)
    styles = tuple(MARKETING_STYLES) if all_styles or style is None else (style,)
    specs = build_prompt_library(catalog, styles=styles)
    if product_id is not None:
        specs = [spec for spec in specs if spec["product_id"] == product_id]
    if seed is not None:
        for index, spec in enumerate(specs):
            spec["seed"] = int(seed) + index

    creative = generator or MarketingImageGenerator(
        model=model, device=device, output_folder=output_folder
    )
    return creative.generate_library(specs, manifest_path=manifest_path)


def generate_variations(
    product_id=None,
    style="catalog",
    strengths=None,
    guidances=None,
    seed=None,
    catalog_path=CATALOG_PATH,
    init_index=None,
    images_folder=PRODUCT_IMAGES_FOLDER,
    output_folder=VARIATION_FOLDER,
    manifest_path=VARIATION_MANIFEST_PATH,
    contact_sheet_path=None,
    model=MARKETING_MODEL,
    device=None,
    generator=None,
):
    """Sweep img2img strength and guidance from catalog init images."""
    catalog = load_catalog(catalog_path)
    selected = _selected_products(catalog, product_id)
    index = init_index or load_init_index()
    specs = build_prompt_library(catalog, styles=(style,))
    specs = [spec for spec in specs if spec["product_id"] in {p["product_id"] for p in selected}]

    strengths = tuple(STRENGTH_SWEEP if strengths is None else strengths)
    guidances = tuple(GUIDANCE_SWEEP if guidances is None else guidances)
    creative = generator or VariationGenerator(
        model=model, device=device, output_folder=output_folder
    )

    assets = []
    for offset, spec in enumerate(specs):
        init = resolve_init_image(spec["product_id"], index=index, images_folder=images_folder)
        spec_seed = int(seed) + offset if seed is not None else None
        for strength in strengths:
            for guidance in guidances:
                assets.append(
                    creative.generate(
                        spec,
                        init,
                        strength=strength,
                        guidance_scale=guidance,
                        seed=spec_seed,
                    )
                )

    contact_sheet = None
    if assets:
        target = Path(contact_sheet_path) if contact_sheet_path else Path(output_folder) / "contact_sheet.png"
        contact_sheet = str(build_contact_sheet(assets, target))
    artifact = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "fashion-product-images as init; catalog prompts from Day 15",
        "strengths": list(strengths),
        "guidances": list(guidances),
        "contact_sheet": contact_sheet,
        "assets": assets,
    }
    _save_json(artifact, manifest_path)
    return artifact


def build_promo_clip(
    manifest_path=VARIATION_MANIFEST_PATH,
    output_path=None,
    selection=None,
    steps_per_pair=None,
    duration_ms=None,
    builder=None,
):
    """Interpolate selected variations into a short clip and record it."""
    manifest = _load_json(manifest_path)
    records = manifest["assets"]
    if selection:
        chosen = set(selection)
        records = [record for record in records if Path(record["output"]).name in chosen]
    if len(records) < 2:
        raise ValueError("A promo clip needs at least two selected images")

    builder = builder or PromoClipBuilder()
    options = {}
    if steps_per_pair is not None:
        options["steps_per_pair"] = steps_per_pair
    if duration_ms is not None:
        options["duration_ms"] = duration_ms
    clip = builder.build(records, output_path=output_path, **options)

    manifest["clip"] = clip
    _save_json(manifest, manifest_path)
    return clip


def curate_campaign(
    manifest_path=VARIATION_MANIFEST_PATH,
    selections_path=CAMPAIGN_SELECTIONS_PATH,
    output_path=CAMPAIGN_SET_PATH,
):
    """Build the campaign-ready set from approved variations and clip."""
    manifest = _load_json(manifest_path)
    return build_campaign_set(manifest, selections_path, output_path)


def _print_specs(specs):
    for spec in specs:
        print(f"\n{spec['product_id']} | {spec['style']} | seed {spec['seed']}")
        print(f"  setting: {spec['setting']}")
        print(f"  prompt: {spec['prompt']}")
        print(f"  negative: {spec['negative_prompt']}")
        print(
            f"  guidance {spec['guidance_scale']} | steps {spec['steps']} | "
            f"{spec['width']}x{spec['height']}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="RetailMind diffusion creative modules")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prompts_parser = subparsers.add_parser("prompts", help="Show or save the prompt library")
    prompts_parser.add_argument("--product", help="Limit to one product_id")
    prompts_parser.add_argument("--style", help="Limit to one style")
    prompts_parser.add_argument("--output", default=None, help="Save the library as JSON")

    generate_parser = subparsers.add_parser("generate", help="Render images with Stable Diffusion")
    generate_parser.add_argument("--product", help="Limit to one product_id")
    generate_parser.add_argument("--style", default="catalog", help="Style to render")
    generate_parser.add_argument("--all-styles", action="store_true")
    generate_parser.add_argument("--seed", type=int, help="Override the fixed seed")
    generate_parser.add_argument("--output", default=MARKETING_OUTPUT_FOLDER)
    generate_parser.add_argument("--manifest", default=MARKETING_MANIFEST_PATH)
    generate_parser.add_argument("--model", default=MARKETING_MODEL)
    generate_parser.add_argument("--device", help="cuda or cpu; auto-detected by default")
    generate_parser.add_argument("--dry-run", action="store_true", help="Show specs only")

    variation_parser = subparsers.add_parser("variations", help="Sweep img2img variations")
    variation_parser.add_argument("--product", help="Limit to one product_id")
    variation_parser.add_argument("--style", default="catalog")
    variation_parser.add_argument("--strengths", help="Comma list, e.g. 0.35,0.55,0.75")
    variation_parser.add_argument("--guidances", help="Comma list, e.g. 5,7.5,10")
    variation_parser.add_argument("--seed", type=int)
    variation_parser.add_argument("--init-folder", default=PRODUCT_IMAGES_FOLDER)
    variation_parser.add_argument("--output", default=VARIATION_FOLDER)
    variation_parser.add_argument("--manifest", default=VARIATION_MANIFEST_PATH)
    variation_parser.add_argument("--model", default=MARKETING_MODEL)
    variation_parser.add_argument("--device", help="cuda or cpu; auto-detected by default")
    variation_parser.add_argument("--dry-run", action="store_true", help="Show inputs only")

    clip_parser = subparsers.add_parser("clip", help="Build a promo GIF from saved variations")
    clip_parser.add_argument("--manifest", default=VARIATION_MANIFEST_PATH)
    clip_parser.add_argument("--output", default=None)
    clip_parser.add_argument("--select", nargs="*", help="Variation filenames to use")
    clip_parser.add_argument("--steps", type=int, default=None)
    clip_parser.add_argument("--duration", type=int, default=None)

    curate_parser = subparsers.add_parser("curate", help="Build the campaign-ready set")
    curate_parser.add_argument("--manifest", default=VARIATION_MANIFEST_PATH)
    curate_parser.add_argument("--selections", default=CAMPAIGN_SELECTIONS_PATH)
    curate_parser.add_argument("--output", default=CAMPAIGN_SET_PATH)

    args = parser.parse_args(argv)

    try:
        if args.command == "prompts":
            artifact = prompt_library(
                output_path=args.output, product_id=args.product, style=args.style
            )
            _print_specs(artifact["prompts"])
            if args.output:
                print(f"\nSaved prompt library -> {args.output}")
            return 0

        if args.command == "generate" and args.dry_run:
            specs = build_prompt_library(
                load_catalog(),
                styles=tuple(MARKETING_STYLES) if args.all_styles else (args.style,),
            )
            if args.product:
                specs = [s for s in specs if s["product_id"] == args.product]
            if args.seed is not None:
                for index, spec in enumerate(specs):
                    spec["seed"] = args.seed + index
            _print_specs(specs)
            print("\nDry run only: no model downloaded and no image saved.")
            return 0

        if args.command == "variations":
            catalog = load_catalog()
            selected = _selected_products(catalog, args.product)
            index = load_init_index()
            strengths = tuple(_float_list(args.strengths) or STRENGTH_SWEEP)
            guidances = tuple(_float_list(args.guidances) or GUIDANCE_SWEEP)
            if args.dry_run:
                specs = build_prompt_library(catalog, styles=(args.style,))
                ids = {product["product_id"] for product in selected}
                for spec in specs:
                    if spec["product_id"] not in ids:
                        continue
                    init = resolve_init_image(
                        spec["product_id"], index=index, images_folder=args.init_folder
                    )
                    print(
                        f"{spec['product_id']} | {spec['style']} | seed {spec['seed']} | "
                        f"init {init['source']} -> {init['path']}"
                    )
                print(
                    f"Sweep: {len(strengths)} strengths x {len(guidances)} guidances "
                    f"= {len(ids) * len(strengths) * len(guidances)} variations"
                )
                print("Dry run only: no model downloaded and no variation saved.")
                return 0

            artifact = generate_variations(
                product_id=args.product,
                style=args.style,
                strengths=strengths,
                guidances=guidances,
                seed=args.seed,
                init_index=index,
                images_folder=args.init_folder,
                output_folder=args.output,
                manifest_path=args.manifest,
                model=args.model,
                device=args.device,
            )
            for record in artifact["assets"]:
                print(
                    f"  {record['product_id']} | strength {record['strength']} | "
                    f"guidance {record['guidance_scale']} -> {record['output']}"
                )
            print(f"Contact sheet -> {artifact['contact_sheet']}")
            print(f"Manifest -> {args.manifest}")
            return 0

        if args.command == "generate":
            artifact = generate_asset(
                product_id=args.product,
                style=args.style,
                all_styles=args.all_styles,
                seed=args.seed,
                output_folder=args.output,
                manifest_path=args.manifest,
                model=args.model,
                device=args.device,
            )
            print(f"Generated {len(artifact['assets'])} asset(s) on {artifact['device']}:")
            for record in artifact["assets"]:
                print(
                    f"  {record['product_id']} | {record['style']} | "
                    f"seed {record['seed']} -> {record['output']}"
                )
            print(f"Manifest -> {args.manifest}")
            return 0

        if args.command == "clip":
            clip = build_promo_clip(
                manifest_path=args.manifest,
                output_path=args.output,
                selection=args.select,
                steps_per_pair=args.steps,
                duration_ms=args.duration,
            )
            print(
                f"Saved clip -> {clip['output']} ({clip['frame_count']} frames, "
                f"{clip['duration_ms']} ms each)"
            )
            print(f"Manifest updated -> {args.manifest}")
            return 0

        artifact = curate_campaign(
            manifest_path=args.manifest,
            selections_path=args.selections,
            output_path=args.output,
        )
        print(f"Curated {len(artifact['variations'])} variations and 1 clip -> {args.output}")
        return 0
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        print(f"Could not complete creative request: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
