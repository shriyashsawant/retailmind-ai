import io
import json
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.assistant import speak
from src.assistant.service import main as assistant_main
from src.assistant.tts import (
    VoiceSynthesizer,
    synthesize_support_reply,
    trim_for_speech,
    write_wav,
)
from src.multimodal import CLIPEncoder, build_product_index, search_products
from src.multimodal.service import main as multimodal_main


class FakeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, text=None, images=None, **kwargs):
        self.calls.append((text, images))
        if text is not None:
            return {"input_ids": list(text)}
        return {"pixel_values": list(images)}


class FakeCLIPModel:
    def get_text_features(self, input_ids, **kwargs):
        return np.asarray(
            [[len(str(text)), 1.0, 0.0, 0.0] for text in input_ids],
            dtype=np.float32,
        )

    def get_image_features(self, pixel_values, **kwargs):
        return np.asarray(
            [[image.size[0], 0.0, 1.0, 0.0] for image in pixel_values],
            dtype=np.float32,
        )


class PositionalEncoder:
    model_name = "fake-clip"

    def embed_text(self, texts):
        return np.asarray(
            [[index + 1.0, 0.0, 0.0, 0.0] for index in range(len(texts))],
            dtype=np.float32,
        )

    def embed_image(self, images):
        return np.asarray(
            [[0.0, index + 1.0, 0.0, 0.0] for index in range(len(images))],
            dtype=np.float32,
        )


class QueryEncoder:
    model_name = "fake-clip"

    def __init__(self, text_vectors=None, image_vectors=None):
        self.text_vectors = text_vectors or {}
        self.image_vectors = image_vectors or {}

    def embed_text(self, texts):
        return np.asarray([self.text_vectors[text] for text in texts], dtype=np.float32)

    def embed_image(self, images):
        return np.asarray(
            [self.image_vectors[str(path)] for path in images], dtype=np.float32
        )


class FakeSpeechProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, text=None, return_tensors=None):
        self.calls.append(text)
        return {"input_ids": [text]}


class FakeSpeechModel:
    def __init__(self):
        self.calls = []

    def generate_speech(self, input_ids, speaker_embedding, vocoder=None):
        self.calls.append((input_ids, speaker_embedding, vocoder))
        return np.linspace(-0.5, 0.5, 800, dtype=np.float32)


class RecordingSynthesizer:
    def synthesize(self, text, output_path=None, **kwargs):
        return {
            "output": output_path or "reports/voice/reply.wav",
            "text": text,
            "word_count": len(text.split()),
            "sample_rate": 16000,
            "model": "fake-tts",
        }


class VoiceTests(unittest.TestCase):
    def test_trim_for_speech_shortens_long_replies(self):
        result = trim_for_speech("one two three four five six", max_words=3)
        self.assertEqual(result, "one two three...")

    def test_write_wav_creates_pcm_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_wav(
                np.linspace(-1.0, 1.0, 400, dtype=np.float32),
                Path(tmp) / "reply.wav",
                sample_rate=8000,
            )
            with wave.open(str(path), "rb") as handle:
                self.assertEqual(handle.getframerate(), 8000)
                self.assertEqual(handle.getnchannels(), 1)
                self.assertEqual(handle.getsampwidth(), 2)
                self.assertEqual(handle.getnframes(), 400)

    def test_voice_synthesizer_uses_injected_components(self):
        processor = FakeSpeechProcessor()
        model = FakeSpeechModel()
        vocoder = object()
        with tempfile.TemporaryDirectory() as tmp:
            synthesizer = VoiceSynthesizer(
                pipeline={
                    "processor": processor,
                    "model": model,
                    "vocoder": vocoder,
                    "device": "cpu",
                },
                output_folder=tmp,
            )
            artifact = synthesizer.synthesize(
                "Hello from RetailMind support.",
                speaker_embedding=np.zeros((1, 512), dtype=np.float32),
                sample_rate=8000,
            )
            self.assertTrue(Path(artifact["output"]).exists())
            self.assertEqual(artifact["word_count"], 4)
            self.assertEqual(artifact["sample_rate"], 8000)
        self.assertEqual(processor.calls, ["Hello from RetailMind support."])
        self.assertEqual(model.calls[0][2], vocoder)

    def test_synthesize_support_reply_marks_source(self):
        artifact = synthesize_support_reply(
            "Your order ships today.", synthesizer=RecordingSynthesizer()
        )
        self.assertEqual(artifact["source"], "Day 14 support answer")
        self.assertEqual(artifact["word_count"], 4)


class ClipEncoderTests(unittest.TestCase):
    def test_encoder_embeds_text_and_images_with_clip_fakes(self):
        encoder = CLIPEncoder(
            model=FakeCLIPModel(), processor=FakeProcessor(), model_name="fake-clip"
        )
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "photo.png"
            Image.new("RGB", (64, 64), (30, 60, 90)).save(image_path)
            text = encoder.embed_text(["wireless headphones", "running shoes"])
            images = encoder.embed_image([image_path, image_path])
        self.assertEqual(text.shape, (2, 4))
        self.assertEqual(images.shape, (2, 4))
        self.assertAlmostEqual(float(np.linalg.norm(text[0])), 1.0, places=5)

    def test_build_product_index_writes_text_image_and_joined_vectors(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "clip_index.json"
            artifact = build_product_index(
                index_path=index_path,
                encoder=PositionalEncoder(),
                images_folder=Path(tmp) / "missing",
            )
            with open(index_path, encoding="utf-8") as handle:
                saved = json.load(handle)
        self.assertEqual(
            [product["product_id"] for product in artifact["products"]],
            ["RM-AUDIO-01", "RM-HOME-02", "RM-FIT-03"],
        )
        self.assertEqual(len(saved["products"]), 3)
        self.assertEqual(len(saved["products"][0]["vector"]), 4)
        self.assertEqual(saved["products"][0]["image_source"], "placeholder")


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.products = [
            {
                "product_id": "RM-AUDIO-01",
                "name": "Studio Wireless Headphones",
                "category": "Audio",
                "price": "$149.00",
                "image_source": "placeholder",
                "text_vector": [1.0, 0.0, 0.0, 0.0],
                "image_vector": [0.0, 1.0, 0.0, 0.0],
                "vector": [0.71, 0.71, 0.0, 0.0],
            },
            {
                "product_id": "RM-HOME-02",
                "name": "Ceramic Desk Lamp",
                "category": "Home",
                "price": "$79.00",
                "image_source": "kaggle",
                "text_vector": [0.0, 1.0, 0.0, 0.0],
                "image_vector": [1.0, 0.0, 0.0, 0.0],
                "vector": [0.71, 0.71, 0.0, 0.0],
            },
            {
                "product_id": "RM-FIT-03",
                "name": "Trail Running Shoes",
                "category": "Fitness",
                "price": "$119.00",
                "image_source": "placeholder",
                "text_vector": [0.0, 0.0, 1.0, 0.0],
                "image_vector": [0.0, 0.0, 0.0, 1.0],
                "vector": [0.0, 0.0, 0.71, 0.71],
            },
        ]

    def write_index(self, path):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model": "fake-clip", "products": self.products}, handle)

    def test_text_search_ranks_by_text_vector(self):
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "clip_index.json"
            self.write_index(index_path)
            encoder = QueryEncoder(
                text_vectors={"wireless headphones": [1.0, 0.0, 0.0, 0.0]}
            )
            result = search_products(
                query_text="wireless headphones",
                index_path=index_path,
                encoder=encoder,
                limit=2,
            )
        self.assertEqual(result["mode"], "text")
        self.assertEqual(result["results"][0]["product_id"], "RM-AUDIO-01")
        self.assertEqual([item["rank"] for item in result["results"]], [1, 2])

    def test_image_search_ranks_by_image_vector(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "query.png"
            Image.new("RGB", (32, 32), (10, 20, 30)).save(image_path)
            index_path = Path(tmp) / "clip_index.json"
            self.write_index(index_path)
            encoder = QueryEncoder(
                image_vectors={str(image_path): [1.0, 0.0, 0.0, 0.0]}
            )
            result = search_products(
                query_image=image_path,
                index_path=index_path,
                encoder=encoder,
                limit=1,
            )
        self.assertEqual(result["mode"], "image")
        self.assertEqual(result["results"][0]["product_id"], "RM-HOME-02")

    def test_multimodal_search_blends_text_and_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "query.png"
            Image.new("RGB", (32, 32), (10, 20, 30)).save(image_path)
            index_path = Path(tmp) / "clip_index.json"
            self.write_index(index_path)
            encoder = QueryEncoder(
                text_vectors={"running shoes": [0.0, 0.0, 1.0, 0.0]},
                image_vectors={str(image_path): [0.0, 0.0, 0.0, 1.0]},
            )
            result = search_products(
                query_text="running shoes",
                query_image=image_path,
                index_path=index_path,
                encoder=encoder,
                limit=3,
            )
        self.assertEqual(result["mode"], "text+image")
        self.assertEqual(result["results"][0]["product_id"], "RM-FIT-03")

    def test_search_requires_a_query(self):
        with self.assertRaises(ValueError):
            search_products(index_path="missing.json", encoder=QueryEncoder())


class ServiceTests(unittest.TestCase):
    def test_multimodal_cli_search_prints_ranked_results(self):
        buffer = io.StringIO()
        fake_result = {
            "mode": "text",
            "results": [
                {
                    "rank": 1,
                    "product_id": "RM-AUDIO-01",
                    "name": "Studio Wireless Headphones",
                    "score": 0.9,
                    "image_source": "placeholder",
                }
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            index_path = Path(tmp) / "clip_index.json"
            index_path.write_text("{}", encoding="utf-8")
            with patch(
                "src.multimodal.service.search_products", return_value=fake_result
            ), redirect_stdout(buffer):
                code = multimodal_main(["search", "headphones", "--index", str(index_path)])
        self.assertEqual(code, 0)
        self.assertIn("mode: text", buffer.getvalue())
        self.assertIn("RM-AUDIO-01", buffer.getvalue())

    def test_speak_dry_run_skips_tts(self):
        with patch(
            "src.assistant.service.answer", return_value="Hello from support"
        ), patch(
            "src.assistant.service.synthesize_support_reply",
            side_effect=AssertionError,
        ):
            artifact = speak("How long is the warranty?", dry_run=True)
        self.assertEqual(artifact["text"], "Hello from support")
        self.assertIsNone(artifact["output"])
        self.assertTrue(artifact["dry_run"])

    def test_speak_builds_voice_artifact(self):
        with patch(
            "src.assistant.service.answer", return_value="It ships today"
        ):
            artifact = speak(
                "When does it ship?",
                product_id="RM-AUDIO-01",
                synthesizer=RecordingSynthesizer(),
                output_path="reports/voice/shipping.wav",
            )
        self.assertEqual(artifact["product_id"], "RM-AUDIO-01")
        self.assertEqual(artifact["output"], "reports/voice/shipping.wav")
        self.assertEqual(artifact["word_count"], 3)

    def test_assistant_cli_speak_prints_reply_and_audio_path(self):
        buffer = io.StringIO()
        artifact = {
            "question": "When does it ship?",
            "product_id": None,
            "text": "It ships today",
            "output": "reports/voice/shipping.wav",
        }
        with patch(
            "src.assistant.service.speak", return_value=artifact
        ), redirect_stdout(buffer):
            code = assistant_main(["speak", "When does it ship?"])
        self.assertEqual(code, 0)
        self.assertIn("It ships today", buffer.getvalue())
        self.assertIn("Saved voice -> reports/voice/shipping.wav", buffer.getvalue())

    def test_assistant_cli_search_uses_catalog_search(self):
        buffer = io.StringIO()
        fake_result = {
            "mode": "text",
            "results": [
                {
                    "rank": 1,
                    "product_id": "RM-FIT-03",
                    "name": "Trail Running Shoes",
                    "score": 0.8,
                    "image_source": "placeholder",
                }
            ],
        }
        with patch(
            "src.assistant.service.search_catalog", return_value=fake_result
        ), redirect_stdout(buffer):
            code = assistant_main(["search", "running", "--limit", "1"])
        self.assertEqual(code, 0)
        self.assertIn("RM-FIT-03", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
