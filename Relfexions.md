# NLP4 – Do Transformers rely on word order as much as we expect?

## Notre question :
Dans quelle mesure les Transformers dépendent-ils de l’ordre des mots pour comprendre une phrase ? Cette dépendance varie-t-elle selon l’architecture (encodeur ou décodeur), la tâche et la présence d’un encodage positionnel (PE) ?

## Info de la recherche bibliographique :
- **Pham et al. (2021) – Out of Order** : les modèles BERT conservent une grande partie de leurs prédictions lorsque les mots sont mélangés. Cela suggère qu’ils utilisent parfois des indices lexicaux plutôt que l’ordre des mots.
- **Sinha et al. (2021) – Masked Language Modeling and the Distributional Hypothesis** : les modèles pré-entraînés sur des phrases mélangées peuvent malgré tout obtenir de bonnes performances. Les cooccurrences entre les mots jouent donc un rôle important.
- **Abdou et al. (2022) – Word Order Does Matter** : l’ordre reste essentiel pour certaines tâches. Les résultats dépendent aussi de la méthode utilisée pour mélanger les mots, notamment avant ou après la tokenisation.
- **Haviv et al. (2022) – Transformer Language Models without Positional Encodings Still Learn Positional Information** : les décodeurs peuvent retrouver indirectement des informations de position grâce au masque causal, même sans encodage positionnel explicite.

## Notre plan

- **I/ Mesurer la dépendance à l’ordre des mots**
  - Entraîner les modèles sur des phrases normales.
  - Tester leurs performances avec des phrases de plus en plus mélangées.
  - Comparer les encodeurs (BERT, DistilBERT) et le décodeur (GPT-2) (encodeurs peut-être réduit a DistilBERT pour des raisons de temps de calcul).

- **II/ Vérifier si les tâches peuvent être résolues sans l’ordre des mots**
  - Entraîner et tester les modèles sur des phrases mélangées.
  - Comparer les résultats avec ceux obtenus sur des phrases normales.
  - Utiliser TF-IDF comme baseline « sac de mots ».

- **III/ Étudier le rôle de l’encodage positionnel**
  - Comparer des modèles avec et sans information positionnelle.
  - Observer les différences entre encodeurs et décodeurs.
  - Étudier également la perplexité de GPT-2 sur des phrases normales et mélangées.

### Sur quelles tâches :
- **SST-2** : analyse de sentiment.
- **RTE** : inférence entre deux phrases.
- **CoLA** : acceptabilité grammaticale.
- **WikiText** : évaluation de la perplexité de GPT-2.

### Métriques :
- Accuracy pour SST-2 et RTE.
- MCC pour CoLA.
- Perplexité pour GPT-2 sur WikiText.
- Chute relative des performances lorsque l’ordre est perturbé.
- Moyenne et écart-type sur trois graines aléatoires.

### Sources bibliographiques principales :
1. Pham et al. (2021), [*Out of Order: How Important Is The Sequential Order of Words in a Sentence in Natural Language Understanding Tasks?*](https://arxiv.org/abs/2012.15180)
2. Sinha et al. (2021), [*Masked Language Modeling and the Distributional Hypothesis: Order Word Matters Pre-training for Little*](https://arxiv.org/abs/2104.06644)
3. Abdou et al. (2022), [*Word Order Does Matter (And Shuffled Language Models Know It)*](https://arxiv.org/abs/2203.10995)
4. Haviv et al. (2022), [*Transformer Language Models without Positional Encodings Still Learn Positional Information*](https://arxiv.org/abs/2203.16634)