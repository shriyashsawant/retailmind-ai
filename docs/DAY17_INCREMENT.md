# Day 17 increment: TTS voice replies and CLIP multimodal search

## What was added
- `src/assistant/tts.py`: Hugging Face SpeechT5 text-to-speech via `transformers`, lazy model loading, short-reply trimming, neutral speaker embedding and mono PCM WAV writing with the standard library.
- `src/multimodal/encoder.py`: `CLIPEncoder` embeds product text and images with `CLIPModel` and `CLIPProcessor`, normalizing every vector for cosine similarity.
- `src/multimodal/index.py`: builds `reports/clip_index.json` from Day 14 catalog text and Day 16 catalog images, then searches by text, image, or both.
- `src/multimodal/service.py` plus `src/multimodal/__main__.py`: catalog UX commands `python -m src.multimodal build` and `python -m src.multimodal search`.
- `src/assistant/service.py`: adds `python -m src.assistant speak` for spoken support replies and `python -m src.assistant search` so the same CLIP search is available in the assistant UX.
- `src/config.py`, `src/assistant/__init__.py` and `.gitignore`: Day 17 model names, file paths and result limit; generated WAV files and the CLIP index are ignored.
- `tests/test_day17.py`: 15 offline tests with fake TTS components and fake CLIP features, covering WAV writing, reply trimming, embedding normalization, index building, all three search modes and all four new CLI paths.
- `notebooks/14_day17_voice_clip_search.ipynb`: saved walkthrough using fake TTS and CLIP components so it runs on any laptop.
- No new package was required: Hugging Face TTS (SpeechT5) and CLIP are both provided by the already-installed `transformers` and `torch` libraries.

## How it connects to earlier days
- Day 14 supplied the grounded support answer and the catalog text. Day 17 speaks that answer and embeds the same catalog descriptions.
- Day 15 supplied brand voice and approved visual language; Day 17 does not replace generation — it adds voice and retrieval around it.
- Day 16 supplied the catalog image resolver and the placeholder fallback for missing Fashion Product Images files. The CLIP index embeds those same product images.
- The `*_service.py` pattern continues: `speak()`, `search_catalog()`, `build_index()` and `search()` are small public functions behind CLIs.
- This closes the generation track: text (Days 12–14), image (Day 15), video (Day 16), voice and multimodal search (Day 17) now live in one repo.

## The three teaching sessions
1. **TTS.** Text-to-speech turns the assistant's written answer into speech. SpeechT5 writes a real WAV file at 16 kHz; we keep replies short and use a neutral speaker vector so the CLI works without a voice sample.
2. **CLIP embeddings.** A text description and a picture of the same product can be encoded into the same numeric space. CLIP makes a text vector and an image vector comparable, so "wireless headphones" can rank the matching photo.
3. **Multimodal search.** Text-only search compares the query with product text; image-only search compares with product photos; combined search blends the two query vectors with a 0.5/0.5 weight and ranks the catalog.

## What happened in this increment
1. The SpeechT5 TTS module was added behind a lazy loader and a `VoiceSynthesizer` facade.
2. The assistant CLI gained `speak` and a dry-run mode that prints the reply without downloading a model.
3. The CLIP encoder and product index were added, using real Kaggle images when present and labeled placeholders otherwise.
4. Text, image and combined search were wired into both the catalog CLI and the assistant CLI.
5. Fifteen offline tests were added with fake models so no API key, GPU, network or audio file is needed to verify the code.

## Results
No real model weights were downloaded in this session and no real WAV or index was committed: the environment has no GPU and the Kaggle image folder is not bundled. The code loads SpeechT5 and CLIP on the first real call. On a machine with the models available:

```bash
python -m src.multimodal build
python -m src.multimodal search "wireless headphones with long battery life"
python -m src.multimodal search --image data/fashion_product_images/images/RM-AUDIO-01.jpg
python -m src.assistant search "wireless headphones" --image data/fashion_product_images/images/RM-AUDIO-01.jpg
python -m src.assistant speak "How long does the battery last?" --product RM-AUDIO-01
```

These commands write `reports/clip_index.json` and `reports/voice/*.wav`; both are gitignored. All 56 offline tests pass: 41 from earlier days and 15 new Day 17 tests.

## Business value
Customers can hear support answers instead of reading them, and shoppers can find a product by describing it or by showing a picture. Both features reuse the same catalog and assistant, so accessibility and product discovery improve without a second platform.

## Open blockers / honest notes
1. **No real audio or embeddings were rendered here.** The first real `speak`, `build` or non-dry search downloads Hugging Face models; offline tests inject fakes.
2. **The Kaggle images are not bundled.** Placeholder cards keep the workflow runnable, but real product photos materially improve image search.
3. **SpeechT5's neutral speaker vector is a demo voice.** A real brand voice would need a speaker sample and human review of pronunciation.
4. **CLIP search is lexical-semantic, not a vector database.** The index is a small JSON file with cosine ranking; Phase 4 will add a proper grounded retrieval layer.
5. **Image search quality depends on the product photo.** Cropping, background and lighting affect the ranking just as they do for any vision model.
6. **Next iteration (Phase 4):** build a vector-DB knowledge base for grounded retrieval.
