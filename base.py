"""

Usage (Colab) :
    !pip install -q transformers datasets evaluate accelerate scikit-learn
    !python baseline.py
"""
import json
import math
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, matthews_corrcoef
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                          AutoTokenizer, Trainer, TrainingArguments)

MODELS = ["bert-base-uncased", "distilbert-base-uncased", "gpt2"]
TASKS = {  # nom GLUE : (colonnes de texte, métrique)
    "sst2": (("sentence",), "acc"),
    "rte": (("sentence1", "sentence2"), "acc"),
    "cola": (("sentence",), "mcc"),
}
SEEDS = [0, 1, 2]
MAX_LEN = 128


def identity(text):
    """Point d'entrée des futures perturbations (permutation, etc.). Ici : aucune."""
    return text


def metric_fn(kind):
    def compute(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        if kind == "mcc":
            return {"score": matthews_corrcoef(labels, preds)}
        return {"score": accuracy_score(labels, preds)}
    return compute


def run_classification(model_name, task, seed, transform=identity):
    cols, kind = TASKS[task]
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:  # GPT-2 n'a pas de token de padding
        tok.pad_token = tok.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id

    ds = load_dataset("nyu-mll/glue", task)

    def encode(batch):
        texts = [transform(t) for t in batch[cols[0]]]
        if len(cols) == 1:
            return tok(texts, truncation=True, max_length=MAX_LEN)
        texts2 = [transform(t) for t in batch[cols[1]]]
        return tok(texts, texts2, truncation=True, max_length=MAX_LEN)

    ds = ds.map(encode, batched=True)
    args = TrainingArguments(
        output_dir=f"out/{model_name}-{task}-{seed}",
        learning_rate=2e-5, num_train_epochs=3,
        per_device_train_batch_size=32, per_device_eval_batch_size=64,
        seed=seed, eval_strategy="no", save_strategy="no",
        report_to="none", fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds["train"],
                      eval_dataset=ds["validation"], processing_class=tok,
                      compute_metrics=metric_fn(kind))
    trainer.train()
    return trainer.evaluate()["eval_score"]


@torch.no_grad()
def gpt2_perplexity(transform=identity, max_len=1024, stride=512):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()
    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = transform("\n\n".join(test["text"]))
    ids = tok(text, return_tensors="pt").input_ids
    seq_len, nll_sum, prev_end = ids.size(1), 0.0, 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_len, seq_len)
        trg_len = end - prev_end
        chunk = ids[:, begin:end].to(device)
        target = chunk.clone()
        target[:, :-trg_len] = -100
        nll_sum += model(chunk, labels=target).loss.item() * trg_len
        prev_end = end
        if end == seq_len:
            break
    return math.exp(nll_sum / seq_len)


if __name__ == "__main__":
    results = {}
    for m in MODELS:
        for t in TASKS:
            scores = [run_classification(m, t, s) for s in SEEDS]
            results[f"{m}|{t}"] = {"mean": float(np.mean(scores)),
                                   "std": float(np.std(scores)), "runs": scores}
            print(m, t, results[f"{m}|{t}"])
    results["gpt2|wikitext_ppl"] = gpt2_perplexity()
    print("GPT-2 perplexité WikiText :", results["gpt2|wikitext_ppl"])
    with open("baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)