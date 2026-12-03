# Day 23 increment: parameter-efficient retail support fine-tuning

## What was added

- `src/assistant/lora.py` builds instruction/answer examples from the approved product catalog and store policies, then fine-tunes a small chat model with PEFT LoRA.
- The examples include the relevant source context and a few no-context questions that teach the assistant to abstain when retrieval has no answer.
- Product and policy sources are split as groups, so a source cannot appear in both the training and validation sets. The report compares base-model and adapter held-out token loss and records the number of trainable parameters and adapter size.
- The checked-in JSONL has 22 examples: 12 product, 8 policy, and 2 abstention examples. The deterministic source-level split currently gives 16 training and 6 validation examples, holding out one product and one policy source.
- `LoRAChatModel` loads the saved adapter lazily. The new `lora-ask` command passes retrieved RAG context to this local generator and can print the supporting citations.
- `src/assistant/service.py` adds `lora-build`, `lora-train`, and `lora-ask`; `requirements.txt` includes PEFT and Accelerate; the generated adapter is git-ignored.
- The existing Gemini-powered assistant remains the default. The adapter is an optional local support generator, and the RAG index remains the source of factual product and policy evidence.

## Run

For the shortest guided version, open [`notebooks/19_day23_lora_finetuning.ipynb`](../notebooks/19_day23_lora_finetuning.ipynb) from the repository root. Install the project requirements first.

```bash
python -m src.assistant lora-build
python -m src.assistant lora-train --epochs 3
python -m src.rag build  # once, if the Day 18 index is missing
python -m src.assistant lora-ask "What is the return window?" --show-sources
```

The default base model is `Qwen/Qwen2.5-0.5B-Instruct`. Training downloads that model and uses a GPU when available; CPU training is supported but may be slow. The adapter stays in `models/retail_support_lora/`, and the training/evaluation report is written to `reports/day23_lora_training.json`.

## How it connects to earlier days

Day 18–20 retrieval still selects the source passages. Day 23 adapts only a small set of model weights to RetailMind's answer style and product/policy patterns; it does not replace retrieval or order/inventory tools from Day 21. The local adapter can generate a cited support answer without calling Gemini.

The implementation follows the PEFT adapter pattern and applies the model's own chat template to training examples, as recommended by the [Hugging Face PEFT guide](https://huggingface.co/docs/transformers/peft) and [chat-template training guide](https://huggingface.co/docs/transformers/chat_templating).

## Business value and limits

LoRA updates a small adapter instead of all base-model weights, so the specialization artifact is smaller and the trainable parameter count is reported. The held-out loss comparison makes the cost/quality trade-off visible.

The current catalog is small, and the generated training examples are synthetic paraphrases of that approved data. A lower validation loss is not proof that every generated answer is correct; the runtime keeps RAG grounding and citations. No training run has been performed in the local shell because `peft` and `accelerate` are not installed there. Transformers is installed, but the adapter dependencies still need to be installed before training.
