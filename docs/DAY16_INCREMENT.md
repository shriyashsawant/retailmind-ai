# Day 16 increment: image variations and a promo clip

## What was added
- `src/creative/init_images.py`: maps `product_id` to a catalog image in `data/fashion_product_images/images/` using `data/catalog_init_index.json`. If the Kaggle files are not present, it creates a clearly labeled placeholder card so the module still runs; real files are always preferred.
- `src/creative/variations.py`: lazily loads `StableDiffusionImg2ImgPipeline`, center-crops the init image to 512×512, and generates variations at a chosen `strength` and `guidance_scale` with a fixed seed. It also sweeps a strength × guidance grid and builds a labeled contact sheet for curation.
- `src/creative/video.py`: linearly interpolates between selected keyframes and saves an animated GIF promo clip with Pillow, which ships with diffusers. No video encoder outside this day's library set is needed.
- `src/creative/curation.py` plus `data/campaign_selections.json`: three hand-picked variation filenames and the approved clip are recorded in a checked-in selection file, and `curate` builds `reports/campaign_set.json` from the generated manifest.
- `src/creative/service.py`: the creative CLI now has `variations`, `clip` and `curate` alongside Day 15's `prompts` and `generate`. `variations --dry-run` shows the init source and sweep size without loading a model.
- `tests/test_day16.py`: 13 offline tests with a fake img2img pipeline and real Pillow images, covering init resolution, center-cropping, variation controls, the 9-image sweep, interpolation frame counts, GIF writing, curation and the CLI.
- `notebooks/13_day16_variations_video.ipynb`: saved walkthrough using placeholder inits and a fake pipeline.
- `src/config.py` and `.gitignore`: Day 16 paths and sweep settings; generated variations, clips and manifests are ignored while the two selection JSON files are committed.

## How it connects to earlier days
- Day 15 built the catalog prompts and fixed seeds; Day 16 feeds those same prompts into img2img instead of text-to-image. One catalog now supports still assets, variations and a clip.
- The init images come from the Fashion Product Images dataset referenced by `PRODUCT_IMAGES_FOLDER` in `src/config.py` (the same folder Day 6 could use for real product photos).
- The `*_service.py` pattern continues: `generate_variations()`, `build_promo_clip()` and `curate_campaign()` are small public functions behind the CLI.
- Days 1–15 are unchanged apart from extending the creative package, the shared config, the README and dependencies (no new dependency was added in Day 16).

## The three teaching sessions
1. **img2img and strength.** Text-to-image starts from noise; img2img starts from a real catalog photo. `strength` says how much we are allowed to change it: `0.35` stays close to the original, `0.75` reinterprets it. The prompt still steers the result toward the brand.
2. **Sweep fidelity vs creativity.** We try 3 strengths (`0.35`, `0.55`, `0.75`) × 3 guidance scales (`5.0`, `7.5`, `10.0`) with the same seed, so the only differences are the two controls we are studying. A contact sheet puts all nine next to each other for a human to pick from. Guidance, as on Day 15, says how strongly the model follows the prompt.
3. **Clip and curation.** Linear blends between three approved stills make a short, smooth sequence; saving the frames as a GIF gives a promo clip without adding a video library. Curation is explicit: the selected filenames are written down, so the final campaign set can be rebuilt from the manifest without guessing.

## What happened in this increment
1. The init index was added and three products were mapped to catalog image filenames, with a placeholder fallback.
2. The img2img generator was built with the same lazy-loading and seeded-generator pattern as Day 15.
3. A 3×3 sweep produced nine records per product with traceable strength, guidance, seed and init source.
4. Keyframe interpolation and GIF export were added for short promo clips.
5. The chosen filenames were committed as a selection file, and `curate` assembles the final manifest.

## Results
No real image or clip was rendered in this session: there is no GPU and the Kaggle image folder is not in the repo. The code loads the real diffusers img2img pipeline on the first `variations` call and falls back to labeled init cards when Kaggle files are absent. On a GPU runtime:

```bash
python -m src.creative variations --product RM-AUDIO-01 --style catalog
python -m src.creative clip --select \
  RM-AUDIO-01_catalog_s0.35_g5_seed101.png \
  RM-AUDIO-01_catalog_s0.55_g7.5_seed101.png \
  RM-AUDIO-01_catalog_s0.75_g10_seed101.png
python -m src.creative curate
```

writes `reports/variations/`, `reports/promos/hero_promo.gif`, `reports/variation_manifest.json` and `reports/campaign_set.json`. All four are gitignored; only the selection files are committed.

## Business value
One approved product photo can become a family of controlled variations and a short campaign clip without another shoot. The sweep and contact sheet make the creative decision visible, and the curated manifest makes the final asset set reproducible for the next campaign.

## Open blockers / honest notes
1. **A GPU is strongly recommended.** Img2img with 30 steps at 512×512 is slow on CPU. The CLI auto-detects CUDA and falls back to CPU.
2. **The Kaggle images are not bundled.** Drop `fashion-product-images-small` files into `data/fashion_product_images/images/` or edit `data/catalog_init_index.json`; until then you get labeled placeholder cards.
3. **The clip is a GIF, not MP4.** MP4 needs an encoder package that is outside this day's library set. The GIF is still a real short, looping promo clip and opens in any browser.
4. **Interpolation is linear**, not a learned video model. It is predictable and cheap; camera motion and lip sync are out of scope.
5. **Human approval still matters.** Diffusion can distort product details, so only curated assets go into `campaign_set.json`.
6. **Next iteration (Try-It-Out Challenge):** add TTS voice replies and CLIP-based multimodal product search, closing the generation track.
