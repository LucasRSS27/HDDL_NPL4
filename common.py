"""
Briques communes du projet NLP4 : chargement GLUE, perturbation par
permutation de mots, fine-tuning, évaluation, perplexité de GPT-2 et
journalisation des résultats dans un CSV.

Hyperparamètres hérités de base.py : 3 époques, batch size 32, lr = 2e-5.

UTILISATION DANS UN NOTEBOOK
----------------------------
1. Importer les fonctions et constantes nécessaires :
       from common import (
           SEEDS, TASKS, identity, shuffle,
           train, evaluate, gpt2_perplexity, log_result,
       )

2. Règles générales :
   - `transform` est toujours une fonction `str -> str`.
     * Sans perturbation (baseline) : passer `identity`.
     * Avec perturbation : fixer `level` et `seed` via un `lambda` ou
       `functools.partial` (ex. `lambda x: shuffle(x, level, seed)`).
   - Utiliser la même `seed` dans `transform`, `train` et `log_result`.
   - Une run = (modèle, tâche, graine, niveau, protocole).
     Les graines officielles sont dans `SEEDS` ([0, 1, 2]).

3. Schémas types :
   - Protocole A (train propre, eval perturbé) :
         model = train("distilbert-base-uncased", "cola", seed=0, transform=identity)
         for level in (0.0, 0.25, 0.5, 1.0):
             t_eval = lambda x, lv=level: shuffle(x, lv, seed=0)
             score = evaluate(model, "cola", transform=t_eval)
             log_result("distilbert-base-uncased", "cola", "A", "shuffle", level, 0, score)

   - Protocole B (train perturbé, eval perturbé ou propre) :
         t = lambda x: shuffle(x, level=0.5, seed=0)
         model = train("distilbert-base-uncased", "sst2", seed=0, transform=t)
         score = evaluate(model, "sst2", transform=t)
         log_result("distilbert-base-uncased", "sst2", "B", "shuffle", 0.5, 0, score)

   - Perplexité GPT-2 (sans fine-tuning) :
         ppl = gpt2_perplexity(transform=lambda x: shuffle(x, 0.5, seed=0))
         log_result("gpt2", "wikitext", "A", "shuffle", 0.5, 0, ppl)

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

# Réduction du bruit console (warnings HF Hub, LOAD REPORT, barres tqdm).
# Attention : filterwarnings("ignore") masque aussi les avertissements utiles ;
# en cas de comportement bizarre dans un notebook, commenter cette ligne.
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()
disable_progress_bar()

# --- Configuration ---
# Dictionnaire de référence : nom GLUE -> (colonnes texte d'entrée, métrique)
TASKS = {
    "sst2": (("sentence",), "acc"),
    "rte": (("sentence1", "sentence2"), "acc"),
    "cola": (("sentence",), "mcc"),  # MCC recommandé face au déséquilibre de classes de CoLA
}
METRICS = {"acc": accuracy_score, "mcc": matthews_corrcoef}
SEEDS = [0, 1, 2]  # graines communes à toutes les runs
MAX_LEN = 128      # longueur maximale en tokens pour l'encodage des phrases (GLUE)
CSV_PATH = "results.csv"
CSV_FIELDS = ["model", "task", "protocol", "kind", "level", "seed", "score"]


def identity(text: str) -> str:
    """Transformation neutre (baseline sans perturbation).

    À passer au paramètre `transform` de `encode_split`, `train`, `evaluate`
    ou `gpt2_perplexity` lorsqu'on veut évaluer/entraîner sur le texte d'origine.

    
    """
    return text


def load_task(task: str):
    """Charge une tâche GLUE depuis Hugging Face.



    Args:
        task: "sst2", "rte" ou "cola" (clés de `TASKS`).

    Returns:
        Un `DatasetDict` avec les découpages "train", "validation" et "test".
        Les labels du test GLUE sont cachés : on évalue toujours sur "validation".

    """
    return load_dataset("nyu-mll/glue", task)


def shuffle(text: str, level: float, seed: int) -> str:
    """Permute une fraction `level` des mots de la phrase.

    Tirer `round(level * n)` positions puis imposer une permutation sans point
    fixe garantit que chaque position sélectionnée change effectivement de mot.
    La graine dépend de `(seed, text)` pour assurer la reproductibilité par phrase.

    À noter : `train`, `evaluate` et `gpt2_perplexity` attendent une fonction
    à un seul argument (`str -> str`). Il faut donc figer `level` et `seed`
    avec un `lambda` ou `functools.partial`.

    Args:
        text: la phrase à mélanger. Les mots sont séparés par des espaces :
            la ponctuation collée à un mot ("dog.") se déplace avec lui.
        level: part de mots déplacés, entre 0 (rien) et 1 (tous les mots).
        seed: graine du tirage (utiliser une valeur de `SEEDS`).

    Returns:
        La phrase mélangée. Retourne `text` inchangé si moins de 2 mots sont
        sélectionnés.

    Example:
        >>> shuffle("the quick brown fox jumps", level=0.5, seed=0)
        >>> t = lambda x: shuffle(x, level=0.5, seed=0)  # prête pour `transform=`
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
    """Charge le tokenizer d'un modèle Hugging Face.

    GPT-2 n'a pas de token de padding : on lui attribue celui de fin de texte
    (`eos_token`), sinon le batching des phrases de longueurs différentes échoue.

    Surtout utile si vous appelez `encode_split` directement dans un notebook
    pour déboguer la tokenisation.

    Args:
        model_name: identifiant Hugging Face (ex. "bert-base-uncased", "gpt2").

    Returns:
        Le tokenizer prêt à l'emploi.
    """
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def encode_split(split, task: str, tok, transform):
    """Tokenise un découpage GLUE en appliquant `transform` au texte cible.

    La perturbation a lieu avant la tokenisation, directement sur les mots.

    Convention retenue pour RTE (bi-phrase) : seule la dernière colonne
    (`sentence2`, l'hypothèse) est perturbée ; la prémisse (`sentence1`) reste
    intacte. Pour SST-2 et CoLA, l'unique colonne est perturbée.

    Args:
        split: un découpage Hugging Face, ex. `load_task("cola")["train"]`.
        task: "sst2", "rte" ou "cola".
        tok: tokenizer rendu par `get_tokenizer`.
        transform: fonction `str -> str` appliquée à chaque texte cible.

    Returns:
        Le découpage tokenisé (`input_ids`, `attention_mask`, `label`, etc.).

    Example:
        >>> tok = get_tokenizer("distilbert-base-uncased")
        >>> val_ds = encode_split(load_task("rte")["validation"], "rte", tok, identity)
    """
    cols, _ = TASKS[task]

    def encode(batch):
        texts = [batch[c] for c in cols[:-1]]
        texts.append([transform(t) for t in batch[cols[-1]]])
        return tok(*texts, truncation=True, max_length=MAX_LEN)

    # load_from_cache_file=False évite de réutiliser un encodage perturbé avec un autre seed/level
    return split.map(encode, batched=True, load_from_cache_file=False)


def train(model_name: str, task: str, seed: int, transform=identity):
    """Fine-tune un modèle sur une tâche GLUE et rend le modèle entraîné.

    À utiliser avec :
    - `transform=identity` pour le protocole A (entraînement sur texte propre).
    - `transform=lambda x: shuffle(x, level, seed)` pour le protocole B
      (entraînement sur texte perturbé).

    En protocole A, il suffit d'entraîner le modèle **une seule fois** par
    `(model_name, task, seed)`, puis d'appeler `evaluate` en boucle sur tous
    les niveaux de perturbation pour gagner du temps de calcul.

    Args:
        model_name: "bert-base-uncased", "distilbert-base-uncased" ou "gpt2".
        task: "sst2", "rte" ou "cola".
        seed: graine de l'entraînement (initialisation de la tête de
            classification, ordre des batchs). Ce n'est pas la graine du
            mélange, qui se règle dans `transform`.
        transform: fonction `str -> str` appliquée au texte d'entraînement.

    Returns:
        Le modèle fine-tuné (sur GPU si disponible), à passer directement à
        `evaluate`.

    Example:
        >>> model = train("distilbert-base-uncased", "cola", seed=0, transform=identity)
    """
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
    """Évalue un modèle fine-tuné sur le découpage de validation.

    Ne modifie pas les poids du modèle : vous pouvez réutiliser le même `model`
    plusieurs fois avec différents `transform` (par ex. différents niveaux de
    `shuffle`).

    Args:
        model: modèle rendu par `train`. Le tokenizer est retrouvé à partir
            de `model.name_or_path`, pas besoin de le passer.
        task: "sst2", "rte" ou "cola" (la même que pour `train`).
        transform: fonction `str -> str` appliquée au texte de validation.
            `identity` pour la baseline, `lambda x: shuffle(x, level, seed)`
            pour une perturbation.

    Returns:
        Un float : accuracy pour SST-2 et RTE, MCC pour CoLA (entre -1 et 1).

    Example:
        >>> score_base = evaluate(model, "cola", transform=identity)
        >>> score_shuf = evaluate(model, "cola", transform=lambda x: shuffle(x, 0.5, 0))
    """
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

    Pas de fine-tuning : évalue GPT-2 préentraîné tel quel. Plus la perplexité
    est basse, mieux le texte est prédit.

    `transform` est appliqué ligne par ligne (paragraphe/titre) pour éviter
    de mélanger les mots d'un bout à l'autre du corpus.

    Args:
        transform: fonction `str -> str`. `identity` pour la baseline.
        max_len: taille de fenêtre en tokens (1024 = maximum de GPT-2).
        stride: décalage entre deux fenêtres ; chaque token garde ainsi du
            contexte devant lui.

    Returns:
        La perplexité (float > 0). Ce n'est pas une accuracy/MCC : à tracer
        séparément des scores GLUE dans les graphiques du notebook.

    Example:
        >>> ppl_base = gpt2_perplexity(transform=identity)
        >>> ppl_shuf = gpt2_perplexity(transform=lambda x: shuffle(x, 0.5, seed=0))
        >>> log_result("gpt2", "wikitext", "A", "shuffle", 0.5, 0, ppl_shuf)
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
    """Ajoute une ligne de résultat dans le CSV (crée l'en-tête si absent).

    Le fichier n'est jamais écrasé : chaque appel ajoute une ligne à la fin.
    Attention dans un notebook : relancer une cellule qui appelle `log_result`
    crée un doublon dans le CSV (pensez à filtrer/dédoublonner lors de
    l'analyse avec pandas, ou à supprimer `results.csv` avant une relance complète).

    Args:
        model: nom du modèle (ex. "distilbert-base-uncased").
        task: "sst2", "rte", "cola" (ou "wikitext" pour la perplexité).
        protocol: "A" (train propre) ou "B" (train perturbé).
        kind: type de perturbation, ex. "shuffle".
        level: part de mots déplacés (0 = texte ordonné, baseline).
        seed: graine de la run (utiliser la même que dans `train`/`transform`).
        score: accuracy, MCC ou perplexité selon la tâche.
        path: chemin du fichier CSV (`results.csv` par défaut).

    Example:
        >>> log_result("distilbert-base-uncased", "cola", "A", "shuffle", 0.5, 0, score)
        >>> # Relecture dans un notebook :
        >>> # import pandas as pd; df = pd.read_csv("results.csv")
    """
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