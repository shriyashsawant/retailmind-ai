"""Day 23: train and use a small LoRA adapter for retail support."""

from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

from ..config import (
    CATALOG_PATH,
    DAY23_LORA_ADAPTER_DIR,
    DAY23_LORA_DATA_PATH,
    DAY23_LORA_EPOCHS,
    DAY23_LORA_MAX_LENGTH,
    DAY23_LORA_MODEL,
    DAY23_LORA_REPORT_PATH,
)

LORA_SYSTEM_PROMPT = (
    "You are a concise retail support specialist. Use only the approved reference. "
    "If it does not contain the answer, say you do not know."
)


def _load_catalog(path=CATALOG_PATH):
    with open(path, "r", encoding="utf-8") as file:
        catalog = json.load(file)
    if not isinstance(catalog, dict) or not isinstance(catalog.get("products"), list):
        raise ValueError("Catalog must contain a products list.")
    if not isinstance(catalog.get("store_policies"), list):
        raise ValueError("Catalog must contain a store_policies list.")
    return catalog


def build_lora_examples(catalog_path=CATALOG_PATH):
    """Make simple question, reference, and answer examples from the catalog."""
    catalog = _load_catalog(catalog_path)
    examples = []

    for product in catalog["products"]:
        product_id = str(product["product_id"])
        name = str(product["name"])
        category = str(product.get("category", "general"))
        price = str(product.get("price", "not listed"))
        details = str(product.get("details", "")).strip()
        features = "; ".join(str(item) for item in product.get("features", []))
        context = (
            f"[{product_id}] {name}. Category: {category}. Price: {price}. "
            f"Details: {details} Features: {features}"
        )
        feature_answer = (
            f"The catalog lists these features: {features}."
            if features
            else "The catalog does not list features for this product."
        )
        questions_and_answers = [
            (f"How much does the {name} cost?", f"The catalog lists the {name} at {price}."),
            (f"What category is the {name} in?", f"The catalog lists it in the {category} category."),
            (f"What are the main features of the {name}?", feature_answer),
            (f"Tell me about the {name}.", details),
        ]
        for number, (question, answer) in enumerate(questions_and_answers, start=1):
            if answer:
                examples.append({
                    "example_id": f"product-{product_id}-{number}",
                    "kind": "product",
                    "source_id": product_id,
                    "context": context,
                    "question": question,
                    "answer": answer,
                })

    for policy in catalog["store_policies"]:
        policy_id = str(policy["id"])
        title = str(policy["title"])
        answer = str(policy["text"]).strip()
        context = f"[{policy_id}] {title}: {answer}"
        for number, question in enumerate(
            (f"What is the {title.lower()} policy?", f"Can you summarize the {title.lower()} information?"),
            start=1,
        ):
            examples.append({
                "example_id": f"policy-{policy_id}-{number}",
                "kind": "policy",
                "source_id": policy_id,
                "context": context,
                "question": question,
                "answer": answer,
            })

    refusal = (
        "I don't have enough information in the knowledge base to answer that. "
        "Please contact a support specialist if appropriate."
    )
    for number, question in enumerate(
        ("Do you sell drones?", "Can you tell me my account password?"), start=1
    ):
        examples.append({
            "example_id": f"refusal-{number}",
            "kind": "refusal",
            "source_id": "no-context",
            "context": "No relevant catalog or policy passages were retrieved.",
            "question": question,
            "answer": refusal,
        })
    return examples


def build_lora_dataset(catalog_path=CATALOG_PATH, output_path=DAY23_LORA_DATA_PATH):
    """Save the examples as JSON Lines so they are easy to inspect."""
    examples = build_lora_examples(catalog_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")
    return {
        "output_path": str(output),
        "example_count": len(examples),
        "source_count": len({row["source_id"] for row in examples}),
        "counts_by_kind": {
            kind: sum(row["kind"] == kind for row in examples)
            for kind in sorted({row["kind"] for row in examples})
        },
    }


def _split_by_source(examples, seed=42):
    """Hold out whole products and policies for a fair validation check."""
    rng = random.Random(seed)
    validation_sources = set()
    for kind in ("product", "policy"):
        sources = sorted({row["source_id"] for row in examples if row["kind"] == kind})
        if len(sources) > 1:
            rng.shuffle(sources)
            validation_sources.update((kind, source) for source in sources[:1])

    training = [row for row in examples if (row["kind"], row["source_id"]) not in validation_sources]
    validation = [row for row in examples if (row["kind"], row["source_id"]) in validation_sources]
    if not training or not validation:
        raise ValueError("Add at least two products or policies to create a validation split.")
    held_out = sorted(source for _, source in validation_sources)
    return training, validation, held_out


def _messages(example):
    return [
        {"role": "system", "content": LORA_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Approved reference: {example['context']}\nQuestion: {example['question']}",
        },
        {"role": "assistant", "content": example["answer"]},
    ]


def train_lora(
    catalog_path=CATALOG_PATH,
    data_path=DAY23_LORA_DATA_PATH,
    adapter_dir=DAY23_LORA_ADAPTER_DIR,
    report_path=DAY23_LORA_REPORT_PATH,
    model_name=DAY23_LORA_MODEL,
    epochs=DAY23_LORA_EPOCHS,
    batch_size=2,
    max_length=DAY23_LORA_MAX_LENGTH,
    seed=42,
):
    """Train a LoRA adapter, compare validation loss, and save the results."""
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            default_data_collator,
        )
    except ImportError as error:
        raise RuntimeError("Install requirements.txt to train the Day 23 LoRA adapter.") from error

    if epochs < 1 or batch_size < 1 or max_length < 32:
        raise ValueError("epochs and batch_size must be positive; max_length must be at least 32.")

    examples = build_lora_examples(catalog_path)
    dataset_info = build_lora_dataset(catalog_path, data_path)
    train_rows, validation_rows, held_out_sources = _split_by_source(examples, seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))

    class Examples(torch.utils.data.Dataset):
        def __init__(self, rows):
            texts = [
                tokenizer.apply_chat_template(_messages(row), tokenize=False)
                for row in rows
            ]
            tokens = tokenizer(
                texts, truncation=True, padding="max_length", max_length=max_length
            )
            self.items = []
            for index in range(len(rows)):
                item = {key: torch.tensor(value[index]) for key, value in tokens.items()}
                item["labels"] = item["input_ids"].clone()
                item["labels"][item["attention_mask"] == 0] = -100
                self.items.append(item)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, index):
            return self.items[index]

    training_args = TrainingArguments(
        output_dir=str(Path(adapter_dir).parent / ".retail_support_lora_training"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=2e-4,
        save_strategy="no",
        report_to="none",
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=Examples(train_rows),
        eval_dataset=Examples(validation_rows),
        data_collator=default_data_collator,
    )
    base_loss = trainer.evaluate()["eval_loss"]
    trainer.train()
    lora_loss = trainer.evaluate()["eval_loss"]

    adapter_path = Path(adapter_dir)
    adapter_path.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)

    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base_model": model_name,
        "adapter_dir": str(adapter_path),
        "training_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "held_out_sources": held_out_sources,
        "epochs": epochs,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_parameter_fraction": trainable / total,
        "base_eval_loss": base_loss,
        "lora_eval_loss": lora_loss,
        "eval_loss_change": lora_loss - base_loss,
        "adapter_size_bytes": sum(path.stat().st_size for path in adapter_path.rglob("*")),
        "training_data": dataset_info["output_path"],
    }
    report_file = Path(report_path)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


class LoRAChatModel:
    """Load a saved adapter as a chat model for the existing RAG workflow."""

    def __init__(self, model_name=DAY23_LORA_MODEL, adapter_dir=DAY23_LORA_ADAPTER_DIR):
        self.model_name = model_name
        self.adapter_dir = Path(adapter_dir)
        if not (self.adapter_dir / "adapter_config.json").is_file():
            raise FileNotFoundError(f"Train the adapter first: {self.adapter_dir}")
        self.model = None

    def _load(self):
        if self.model is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Install requirements.txt to use the Day 23 LoRA adapter.") from error

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.adapter_dir)
        base = AutoModelForCausalLM.from_pretrained(self.model_name).to(self.device)
        self.model = PeftModel.from_pretrained(base, self.adapter_dir).eval()

    @staticmethod
    def _as_chat_messages(messages):
        result = []
        for message in messages:
            if isinstance(message, dict):
                role, content = message.get("role", "user"), message.get("content", "")
            else:
                role, content = getattr(message, "type", "user"), getattr(message, "content", str(message))
            role = {"human": "user", "ai": "assistant"}.get(role, role)
            if role in {"system", "user", "assistant"}:
                result.append({"role": role, "content": str(content)})
        return result

    def chat(self, messages, max_tokens=300, temperature=0.2):
        """Generate a reply using the same chat interface as the Gemini client."""
        self._load()
        prompt = self.tokenizer.apply_chat_template(
            self._as_chat_messages(messages), tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        options = {"max_new_tokens": max_tokens, "pad_token_id": self.tokenizer.pad_token_id}
        if temperature and temperature > 0:
            options.update(do_sample=True, temperature=temperature)
        else:
            options["do_sample"] = False
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **options)
        answer = self.tokenizer.decode(
            output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        if not answer:
            raise RuntimeError("The local LoRA model returned an empty answer.")
        return answer
