"""
Baseline d'évaluation (fine-tuning GLUE + perplexité WikiText-2).

Usage (Colab) :
    !pip install -q transformers datasets accelerate scikit-learn
    !python base.py
"""
import json
import math
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, matthews_corrcoef
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# --- Configuration expérimentale ---
MODELS = ["bert-base-uncased", "distilbert-base-uncased", "gpt2"]
TASKS = {  # nom GLUE : (colonnes d'entrée, métrique)
    "sst2": (("sentence",), "acc"),
    "rte": (("sentence1", "sentence2"), "acc"),
    "cola": (("sentence",), "mcc"),  # MCC adapté au déséquilibre de classes de CoLA
}
METRICS = {"acc": accuracy_score, "mcc": matthews_corrcoef}
SEEDS = [0, 1, 2]
MAX_LEN = 128


def identity(text: str) -> str:
    """Point d'entrée pour les futures perturbations (ex. permutation, bruit)."""
    return text


def make_compute_metrics(metric_name: str):
    """Retourne la fonction de scoring attendue par le Trainer Hugging Face."""
    fn = METRICS[metric_name]

    def compute(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"score": fn(labels, preds)}

    return compute


def run_classification(model_name: str, task: str, seed: int, transform=identity) -> float:
    """Fine-tune un modèle sur une tâche GLUE binaire et retourne le score de validation."""
    cols, metric_name = TASKS[task]

    # Chargement tokenizer & modèle ; GPT-2 n'a pas de pad_token par défaut, on réutilise eos_token
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id

    # Chargement et encodage du dataset (1 ou 2 phrases selon la tâche)
    ds = load_dataset("nyu-mll/glue", task)

    def encode(batch):
        texts = [[transform(t) for t in batch[c]] for c in cols]
        return tok(*texts, truncation=True, max_length=MAX_LEN)

    ds = ds.map(encode, batched=True)

    # Hyperparamètres standards de fine-tuning 
    args = TrainingArguments(
        output_dir=f"out/{model_name}-{task}-{seed}",
        learning_rate=2e-5,
        num_train_epochs=3,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        seed=seed,
        eval_strategy="no",
        save_strategy="no",
        report_to="none",
        fp16=torch.cuda.is_available(),  # Accélération GPU si disponible
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tok,
        compute_metrics=make_compute_metrics(metric_name),
    )
    trainer.train()
    return trainer.evaluate()["eval_score"]


@torch.no_grad()
def gpt2_perplexity(transform=identity, max_len: int = 1024, stride: int = 512) -> float:
    """Calcule la perplexité de GPT-2 sur WikiText-2 (test) par fenêtre glissante."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok(transform("\n\n".join(test["text"])), return_tensors="pt").input_ids
    seq_len = ids.size(1)

    nll_sum, prev_end = 0.0, 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_len, seq_len)
        trg_len = end - prev_end  # Nombre de nouveaux tokens réellement évalués

        chunk = ids[:, begin:end].to(device)
        labels = chunk.clone()
        labels[:, :-trg_len] = -100  # -100 masque le contexte déjà scoré dans la CrossEntropyLoss

        # model().loss est une moyenne sur les tokens non masqués -> on pondère par trg_len
        nll_sum += model(chunk, labels=labels).loss.item() * trg_len
        prev_end = end
        if end == seq_len:
            break

    return math.exp(nll_sum / seq_len)


if __name__ == "__main__":
    results = {}
    for model_name in MODELS:
        for task in TASKS:
            scores = [run_classification(model_name, task, s) for s in SEEDS]
            results[f"{model_name}|{task}"] = {
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "runs": scores,
            }
            print(f"{model_name} | {task} :", results[f"{model_name}|{task}"])
            with open("baseline_results.json", "w") as f:
                json.dump(results, f, indent=2)
    ppl = gpt2_perplexity()
    results["gpt2|wikitext_ppl"] = ppl
    print(f"GPT-2 perplexité WikiText : {ppl:.2f}")

    with open("baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
