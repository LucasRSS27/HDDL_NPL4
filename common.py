"""
Briques communes du projet : chargement GLUE, perturbation par permutation
de mots, fine-tuning, évaluation et journalisation CSV.

Hyperparamètres hérités de base.py : 3 époques, batch size 32, lr = 2e-5.
"""
import csv
import math
import os
import random
import warnings

import numpy as np
import torch
from datasets import load_dataset
from datasets.utils.logging import disable_progress_bar
from sklearn.metrics import accuracy_score, matthews_corrcoef
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from transformers.utils import logging as hf_logging

# Réduction du bruit console (warnings HF Hub, LOAD REPORT, barres tqdm)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()
disable_progress_bar()

# --- Configuration ---
TASKS = {  # nom GLUE : (colonnes d'entrée, métrique)
    "sst2": (("sentence",), "acc"),
    "rte": (("sentence1", "sentence2"), "acc"),
    "cola": (("sentence",), "mcc"),  # MCC recommandé face au déséquilibre de classes de CoLA
}
METRICS = {"acc": accuracy_score, "mcc": matthews_corrcoef}
SEEDS = [0, 1, 2]
MAX_LEN = 128
CSV_PATH = "results.csv"
CSV_FIELDS = ["model", "task", "protocol", "kind", "level", "seed", "score"]


def identity(text: str) -> str:
    """Transformation neutre (baseline sans perturbation)."""
    return text


def load_task(task: str):
    """Charge un sous-ensemble de GLUE (splits train / validation / test)."""
    return load_dataset("nyu-mll/glue", task)


def shuffle(text: str, level: float, seed: int) -> str:
    """Permute une fraction `level` ∈ [0, 1] des mots de la phrase (dérangement).

    Tirer round(level * n) positions puis imposer une permutation sans point
    fixe garantit que chaque position sélectionnée change effectivement de mot.
    La graine dépend de (seed, text) pour assurer la reproductibilité par phrase.
    """
    words = text.split()
    k = round(level * len(words))
    if k < 2:  # impossible de permuter moins de 2 éléments
        return text

    rng = random.Random(f"{seed}-{text}")
    positions = rng.sample(range(len(words)), k)

    # Dérangement : tirage par rejet jusqu'à absence de point fixe (p != q)
    # (avec k >= 2, la probabilité de succès converge vite vers 1/e ≈ 0.37)
    while True:
        perm = positions[:]
        rng.shuffle(perm)
        if all(p != q for p, q in zip(positions, perm)):
            break

    out = words[:]
    for src, dst in zip(positions, perm):
        out[dst] = words[src]
    return " ".join(out)


def get_tokenizer(model_name: str):
    """Charge le tokenizer en assignant un pad_token à GPT-2 (absent par défaut)."""
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def encode_split(split, task: str, tok, transform):
    """Tokenise un split GLUE en appliquant `transform` sur le texte cible.

    Convention retenue pour RTE (bi-phrase) : seule la dernière colonne
    (sentence2, l'hypothèse) est perturbée ; la prémisse reste intacte.
    """
    cols, _ = TASKS[task]

    def encode(batch):
        texts = [batch[c] for c in cols[:-1]]
        texts.append([transform(t) for t in batch[cols[-1]]])
        return tok(*texts, truncation=True, max_length=MAX_LEN)

    # load_from_cache_file=False évite de réutiliser un encodage perturbé avec un autre seed/level
    return split.map(encode, batched=True, load_from_cache_file=False)


def train(model_name: str, task: str, seed: int, transform=identity):
    """Fine-tune `model_name` sur `task` (train transformé) et retourne le modèle."""
    tok = get_tokenizer(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id

    train_ds = encode_split(load_task(task)["train"], task, tok, transform)

    args = TrainingArguments(
        output_dir=f"out/{model_name}-{task}-{seed}",
        learning_rate=2e-5,
        num_train_epochs=3,
        per_device_train_batch_size=32,
        seed=seed,
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="no",
        report_to="none",
        disable_tqdm=True,
        log_level="error",
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, processing_class=tok)
    trainer.train()
    return trainer.model


def evaluate(model, task: str, transform=identity) -> float:
    """Évalue un modèle fine-tuné sur le split de validation (Accuracy ou MCC)."""
    _, metric_name = TASKS[task]
    tok = get_tokenizer(model.name_or_path)
    val_ds = encode_split(load_task(task)["validation"], task, tok, transform)

    args = TrainingArguments(
        output_dir="out/eval",
        per_device_eval_batch_size=64,
        report_to="none",
        disable_tqdm=True,
        log_level="error",
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=args, processing_class=tok)
    pred = trainer.predict(val_ds)
    preds = np.argmax(pred.predictions, axis=-1)
    return float(METRICS[metric_name](pred.label_ids, preds))


@torch.no_grad()
def gpt2_perplexity(transform=identity, max_len: int = 1024, stride: int = 512) -> float:
    """Calcule la perplexité de GPT-2 sur WikiText-2 (test) par fenêtre glissante.

    `transform` est appliqué ligne par ligne (paragraphe/titre) pour éviter
    de mélanger les mots d'un bout à l'autre du corpus.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(transform(line) for line in test["text"])
    ids = tok(text, return_tensors="pt").input_ids
    seq_len = ids.size(1)

    nll_sum, prev_end = 0.0, 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_len, seq_len)
        trg_len = end - prev_end  # nombre de nouveaux tokens effectivement scorés

        chunk = ids[:, begin:end].to(device)
        labels = chunk.clone()
        labels[:, :-trg_len] = -100  # -100 exclut le contexte déjà vu de la CrossEntropyLoss

        # La loss retournée est moyennée sur les tokens non masqués : on repondère par trg_len
        nll_sum += model(chunk, labels=labels).loss.item() * trg_len
        prev_end = end
        if end == seq_len:
            break

    return math.exp(nll_sum / seq_len)


def log_result(model: str, task: str, protocol: str, kind: str,
               level: float, seed: int, score: float, path: str = CSV_PATH) -> None:
    """Ajoute une ligne de résultat dans le CSV (crée l'en-tête si absent)."""
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "model": model,
            "task": task,
            "protocol": protocol,
            "kind": kind,
            "level": level,
            "seed": seed,
            "score": score,
        })


if __name__ == "__main__":
    # Vérifications unitaires rapides sur le mélange
    phrase = "the quick brown fox jumps over the lazy dog near the river bank"
    assert shuffle(phrase, 0, 0) == phrase

    for level in (0.25, 0.5, 1.0):
        out = shuffle(phrase, level, 0)
        assert sorted(out.split()) == sorted(phrase.split())  # conservation du lexique
        assert out != phrase                                  # ordre effectivement modifié
        assert out == shuffle(phrase, level, 0)               # reproductibilité
    assert shuffle(phrase, 0.5, 0) != shuffle(phrase, 0.5, 1)
    print("Tests du mélange : OK")

    # Test de bout en bout (protocole A : entraînement propre, évaluation perturbée)
    name, seed, level = "distilbert-base-uncased", 0, 0
    transform_eval = lambda x: shuffle(x, level, seed)

    model = train(name, "cola", seed, transform=identity)
    score = evaluate(model, "cola", transform=transform_eval)
    log_result(name, "cola", "A", "shuffle", level, seed, score)
    print(f"CoLA / DistilBERT (level={level}) : MCC = {score:.3f} -> {CSV_PATH}")