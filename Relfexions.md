# NLP4 – Do Transformers rely on word order as much as we expect?

## Notre question :
Dans quelle mesure les Transformers dépendent-ils de l’ordre des mots pour comprendre une phrase ? Cette dépendance varie-t-elle selon l’architecture (encodeur ou décodeur), la tâche et la présence d’un encodage positionnel (PE) ?

## Info de la recherche bibliographique :
- **Pham et al. (2021) – Out of Order** : les modèles BERT conservent une grande partie de leurs prédictions lorsque les mots sont mélangés. Cela suggère qu’ils utilisent parfois des indices lexicaux plutôt que l’ordre des mots.
- **Sinha et al. (2021) – Masked Language Modeling and the Distributional Hypothesis** : les modèles pré-entraînés sur des phrases mélangées peuvent malgré tout obtenir de bonnes performances. Les cooccurrences entre les mots jouent donc un rôle important.
- **Abdou et al. (2022) – Word Order Does Matter** : l’ordre reste essentiel pour certaines tâches. Les résultats dépendent aussi de la méthode utilisée pour mélanger les mots, notamment avant ou après la tokenisation.
- **Haviv et al. (2022) – Transformer Language Models without Positional Encodings Still Learn Positional Information** : les décodeurs peuvent retrouver indirectement des informations de position grâce au masque causal, même sans encodage positionnel explicite.

## Notre plan

- **I/ Mesurer la dépendance à l’ordre des mots : perturbation à l’inférence**
  - On commence par entraîner les modèles sur des phrases dans leur ordre normal : c’est le *fine-tuning classique*.
  - Une fois entraînés, on leur présente des phrases dont les mots ont été mélangés, sans réentraîner les modèles : c’est la phase d’*inférence* (le modèle fait ses prédictions sur de nouvelles données).
  - On augmente progressivement le niveau de perturbation : 25 %, 50 % ou 100 % des mots déplacés.
  - On compare les performances avant et après perturbation pour mesurer à quel point le modèle dépend de l’ordre appris.
  - On compare plusieurs architectures : BERT et DistilBERT (encodeurs, peut-être qu'on ne fera que DistilBERT car BERT nécessite un trop grand temp d'execution) et GPT-2 (décodeur).

- **II/ Vérifier si les tâches peuvent être résolues sans l’ordre des mots : perturbation pendant le fine-tuning**
  - Contrairement au protocole précédent, on mélange les phrases dès la phase d’entraînement (*fine-tuning*).
  - Le modèle reçoit donc des phrases perturbées pendant son apprentissage, puis des phrases perturbées de la même manière pendant l’évaluation.
  - On compare trois situations : entraînement et test sur des phrases normales, entraînement et test avec 50 % de mots déplacés, puis entraînement et test avec 100 % de mots déplacés.
  - L’objectif est de savoir si le modèle peut apprendre à réaliser une tâche sans disposer de l’ordre original des mots.
  - On compare les résultats avec ceux du protocole I :
    - Si les performances restent bonnes, la tâche peut être résolue en s’appuyant principalement sur les mots présents.
    - Si les performances chutent à l’inférence mais remontent après un fine-tuning perturbé, le modèle utilisait l’ordre par habitude, mais la tâche ne l’exige pas forcément.
    - Si les performances restent faibles dans les deux cas, l’ordre des mots semble réellement nécessaire.
  - On ajoute une baseline TF-IDF + régression logistique, qui représente une approche « sac de mots » : elle utilise les mots présents, mais pas leur ordre.

- **III/ Étudier le rôle de l’encodage positionnel (PE)**
  - Les Transformers traitent les mots en parallèle. L’encodage positionnel (*Positional Encoding*, PE) leur apporte une information sur la position de chaque mot dans la phrase.
  - On cherche à comprendre si cette information est indispensable pour exploiter l’ordre des mots.
  - On compare des modèles avec et sans information positionnelle, en distinguant les encodeurs et les décodeurs.
  - On étudie notamment GPT-2, qui utilise un masque causal : celui-ci peut fournir indirectement une information sur la position des mots, même sans PE explicite.
  - On compare également la perplexité de GPT-2 sur WikiText avec des phrases normales et mélangées. La perplexité mesure l’incertitude du modèle lorsqu’il prédit le mot suivant : plus elle est élevée, plus la prédiction est difficile.
  - **Attention :** si nous supprimons le PE d’un modèle pré-entraîné, cela ne revient pas à utiliser un modèle réellement entraîné sans PE. Cette expérience devra donc être présentée comme un proxy si nous ne disposons pas d'un modèle NoPE adapté.

### Comment fonctionne le shuffle (mélange des mots) ?
- Le *shuffle* consiste à modifier l’ordre des mots d’une phrase tout en conservant les mêmes mots.
- On choisit aléatoirement un pourcentage de mots, puis on les permute entre eux.
- **0 %** : aucun mot n’est déplacé, la phrase reste normale.
- **25 %** : une petite partie des mots est sélectionnée et mélangée.
- **50 %** : la moitié des mots est sélectionnée et mélangée.
- **100 %** : tous les mots sont sélectionnés et mélangés : on obtient une phrase dont l’ordre est entièrement perturbé.
- Le mélange est effectué avant la tokenisation, afin de perturber l’ordre des mots et non celui des sous-mots.
- On utilise trois graines aléatoires (0, 1 et 2) pour répéter les expériences et limiter l'effet du hasard.
- Pour RTE, qui comporte deux phrases, seule la deuxième phrase (*sentence2*) est mélangée.

### Sur quelles tâches :
- **SST-2** : analyse de sentiment (positif ou négatif).
- **RTE** : inférence entre deux phrases (déterminer si une phrase implique une autre).
- **CoLA** : acceptabilité grammaticale (déterminer si une phrase est grammaticalement correcte).
- **WikiText** : évaluation de la perplexité de GPT-2 sur du texte.

### Métriques :
- Accuracy pour SST-2 et RTE.
- MCC pour CoLA.
- Perplexité pour GPT-2 sur WikiText.
- Chute relative des performances lorsque l’ordre est perturbé.
- Moyenne et écart-type des résultats sur trois graines aléatoires.

### Sources bibliographiques principales :
1. Pham et al. (2021), [*Out of Order: How Important Is The Sequential Order of Words in a Sentence in Natural Language Understanding Tasks?*](https://arxiv.org/abs/2012.15180)
2. Sinha et al. (2021), [*Masked Language Modeling and the Distributional Hypothesis: Order Word Matters Pre-training for Little*](https://arxiv.org/abs/2104.06644)
3. Abdou et al. (2022), [*Word Order Does Matter (And Shuffled Language Models Know It)*](https://arxiv.org/abs/2203.10995)
4. Haviv et al. (2022), [*Transformer Language Models without Positional Encodings Still Learn Positional Information*](https://arxiv.org/abs/2203.16634)