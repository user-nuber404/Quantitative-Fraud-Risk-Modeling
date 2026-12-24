# Modélisation du risque de fraude par carte bancaire

Ce projet évalue deux modèles supervisés (`LogisticRegression` et `RandomForestClassifier`) pour la détection de fraude sur le jeu de données public ULB / Kaggle (284 807 transactions sur 48 heures, dont 492 fraudes). L'étude compare les performances statistiques (`Precision`, `Recall`, `F1`, `PR-AUC`), les temps de calcul et une fonction de perte métier en euros dans un cadre expérimental au stade notebook.

## Méthodologie

1. **Audit mémoire et downcasting** : le fichier `creditcard.csv` ne contient aucune valeur manquante. La conversion des colonnes `float64` en `float32` et de `Class` en `int8` réduit l'empreinte RAM du DataFrame de **67,4 MB à 32,9 MB (-51,2 %)**.
2. **Découpage chronologique sur `Time`** : les transactions sont triées par ordre chronologique puis séparées en trois jeux disjoints (60 % Train, 20 % Validation, 20 % Test) pour éviter toute fuite temporelle. Les montants bruts (`Amount`) sont conservés séparément pour calculer la perte en euros.

| Split | Transactions | Fenêtre `Time` (h) | Fraudes | Taux de fraude | Montant total fraude (€) |
| :--- | ---: | :---: | ---: | ---: | ---: |
| Train (60 %) | 170 884 | 0,00 -> 33,44 | 360 | 0,21 % | 40 167,62 |
| Validation (20 %) | 56 961 | 33,44 -> 40,35 | 57 | 0,10 % | 12 231,09 |
| Test (20 %) | 56 962 | 40,35 -> 48,00 | 75 | 0,13 % | 7 729,26 |
| **Total** | **284 807** | **0,00 -> 48,00** | **492** | **0,17 %** | **60 127,97** |

3. **Prétraitement sans fuite de données** : les variables `V1` à `V28` provenant déjà d'une PCA, seules `Amount` et `Time` sont normalisées via deux `RobustScaler` indépendants dans un `ColumnTransformer`, lui-même encapsulé dans un `Pipeline` scikit-learn fitté uniquement sur Train.
4. **Fonction de perte et choix du seuil** : la perte financière combine les fraudes manquées et les fausses alertes (`FN × montant + FP × 15 €`, avec un coût conventionnel de `15 €` par faux positif). Le seuil de décision `tau*` est optimisé uniquement sur Validation, puis évalué sur Test face au seuil par défaut `0,50`.

## Résultats sur le jeu de test

Sur le jeu de test (56 962 transactions, 75 fraudes), la baseline « sans modèle » correspond à une perte de **7 729,26 €**.

| Modèle | Seuil | Precision | Recall | F1 | PR-AUC | FP | FN | Perte totale (€) | Économie vs baseline (€) | Économie (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LogisticRegression` (`balanced`) | `0,50` | 0,0453 | 0,8933 | 0,0862 | 0,7451 | 1 413 | 8 | 23 536,30 | -15 807,04 | -204,51 % |
| `LogisticRegression` (`balanced`) | `tau* = 0,999983` | 0,9434 | 0,6667 | 0,7812 | 0,7451 | 3 | 25 | 3 381,68 | +4 347,58 | +56,25 % |
| `RandomForestClassifier` | `0,50` | 0,9804 | 0,6667 | 0,7937 | 0,8052 | 1 | 25 | 4 002,10 | +3 727,16 | +48,22 % |
| `RandomForestClassifier` | `tau* = 0,317760` | 0,8906 | 0,7600 | 0,8201 | 0,8052 | 7 | 18 | 2 741,81 | +4 987,45 | +64,53 % |

### Temps d'entraînement et d'inférence

| Modèle | Entraînement `fit` (Train) | Inférence `predict_proba` (56 962 tx) | Inférence pour 1 000 tx |
| :--- | ---: | ---: | ---: |
| `LogisticRegression` (`class_weight="balanced"`) | 1,589 s | 20,941 ms | 0,368 ms |
| `RandomForestClassifier` (`n_estimators=50`, `max_depth=10`, `balanced_subsample`) | 7,736 s | 95,142 ms | 1,670 ms |

### Lecture des résultats

- **Impact du seuil sur `LogisticRegression`** : avec `class_weight="balanced"`, les probabilités sont décalées vers le haut. Au seuil `0,50`, le modèle génère 1 413 faux positifs (21 195,00 € de coût de friction) et dégrade fortement la perte face à la baseline. Le réglage de `tau*` sur Validation corrige cet effet et ramène la perte sur Test à 3 381,68 €.
- **Compromis obtenu avec `RandomForestClassifier`** : au seuil `tau* = 0,317760`, la forêt aléatoire obtient la meilleure `PR-AUC` (0,8052), le meilleur `F1` (0,8201) et la perte financière la plus basse (2 741,81 €, soit 4 987,45 € économisés par rapport à la baseline), pour un temps d'inférence de 1,670 ms pour 1 000 transactions.
- **Diagnostic des variables** : dans le `RandomForestClassifier`, les composantes principales ayant le poids le plus élevé sont `V14` (0,2534), `V12` (0,1498), `V4` (0,1157), `V10` (0,0692) et `V17` (0,0684).

## Limites

- **Variables PCA anonymisées** : les colonnes `V1` à `V28` résultent d'une transformation PCA non documentée. L'importance des variables sert uniquement à diagnostiquer le comportement du modèle et ne peut pas être traduite directement en règles métier.
- **Historique limité à 48 heures** : la fenêtre temporelle est trop courte pour évaluer la dérive des comportements de fraude ou les effets de saisonnalité sur plusieurs semaines.
- **Coût de faux positif conventionnel** : le coût de `15 €` par faux positif est une hypothèse fixe utilisée pour l'exercice et devrait être calibré sur des données opérationnelles réelles.
- **Stade notebook** : le projet reste une étude hors ligne au stade notebook (non déployé).

## Installation et reproduction

1. Cloner le dépôt et installer les dépendances :

```bash
pip install -r requirements.txt
```

2. Télécharger le jeu de données [Credit Card Fraud Detection (Kaggle / ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) et placer le fichier `creditcard.csv` à la racine du dépôt.
3. Ouvrir et exécuter toutes les cellules de [`Project_Quantitative_Fraud_Risk_Modeling.ipynb`](Project_Quantitative_Fraud_Risk_Modeling.ipynb) de haut en bas (ou via `jupyter nbconvert --to notebook --execute --inplace Project_Quantitative_Fraud_Risk_Modeling.ipynb`).
