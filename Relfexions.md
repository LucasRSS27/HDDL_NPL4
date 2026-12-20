# NLP4 - Do Transformers rely on word order as much as we expect?

## Notre question :

quand on détruit l'ordre des mots, de combien la performance baisse-t-elle, et cela dépend-il de l'architecture, de la tâche et de la présence du PE ?

## Info de la recherche biblio:

Sur des modèles d'encodeurs (types BERT), l'ordre des mots en lui-même a peu d'importance. Ce qui compte c'est le PE

## Notre plan

- I/ Confirmation de l'indifférence à l'ordre des mots des encodeurs
  - A/ mélange de l'ordre des mots uniquement sur le test
  - B/ mélange au fine-tuning
  - (C/ Sans PE)
- II/ Test sur des modèles types décodeurs
  - A/ mélange de l'ordre des mots uniquement sur le test
  - B/ mélange au fine-tuning
  - (C/ sans PE)

### Sur quelles tâches :

* SST-2 : sentiment
* RTE ou MNLI sous-échantillonné : inférence
* CoLA : acceptabilité, tâche témoin
* Perplexité de GPT-2 sur WikiText : ordonné vs perturbé

### Métriques
*  Accuracy (ou MCC pour CoLA), perplexité pour GPT-2
* Chute relative : (score ordonné − score perturbé) / score ordonné