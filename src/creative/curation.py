"""Curate the hand-picked variations and clip into a campaign-ready manifest."""

import json
from datetime import datetime, timezone
from pathlib import Path

from ..config import CAMPAIGN_SELECTIONS_PATH, CAMPAIGN_SET_PATH


def load_selections(path=CAMPAIGN_SELECTIONS_PATH):
    """Load the approved filenames picked from the sweep contact sheet."""
    with open(path, "r", encoding="utf-8") as handle:
        selections = json.load(handle)
    if "variations" not in selections or "clip" not in selections:
        raise ValueError("Selections need variations and clip keys")
    return selections


def build_campaign_set(manifest, selections_path=CAMPAIGN_SELECTIONS_PATH, output_path=CAMPAIGN_SET_PATH):
    """Pick approved assets from a variation manifest and save the final set."""
    selections = load_selections(selections_path)
    by_name = {Path(record["output"]).name: record for record in manifest["assets"]}

    missing = [name for name in selections["variations"] if name not in by_name]
    if missing:
        raise ValueError(f"Selected variations are missing from the manifest: {missing}")
    selected = [by_name[name] for name in selections["variations"]]

    clip = manifest.get("clip")
    if clip is None or Path(clip["output"]).name != selections["clip"]:
        raise ValueError(f"Selected clip is missing from the manifest: {selections['clip']}")

    artifact = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "Day 16 variation manifest",
        "variations": selected,
        "clip": clip,
    }
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2)
    return artifact
