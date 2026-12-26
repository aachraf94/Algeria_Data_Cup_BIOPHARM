# Algeria Data Cup – Prédiction des anomalies machines (Biopharm)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-EC6B23)
[![Licence MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

Solution au défi Biopharm de l'Algeria Data Cup : à partir des journaux d'événements des machines, estimer la probabilité de
chaque type d'événement (erreur, avertissement, arrêt d'urgence, interruption de connexion…).

## Approche

- **Données** : lieu, valeur, ancienne et nouvelle valeur de chaque événement, puis variables de date
- **Modèles comparés** : XGBoost, Random Forest, Gradient Boosting et SVM, avec recherche d'hyperparamètres
- **Sortie** : une probabilité par type d'événement (14 types), avec lissage et softmax

Le modèle atteint une exactitude de **0,98** sur 32 537 événements de validation. Les classes sont très déséquilibrées : ce score
reflète surtout les types fréquents, les types rares restent plus difficiles à prédire.

## Fichiers

| Fichier | Contenu |
|---|---|
| `IEC_BIOPHARM_Prédiction_des_anomalies_machines.ipynb` | Analyse, modèles et prédictions |
| `test.py` | Version courte avec XGBoost |
| `event_type_counts.csv` | Nombre d'événements par type |
| `Sample_submission_BIOPHARM.csv` | Format de soumission |
| `Updated_submission_BIOPHARM.csv` | Exemple de prédictions produites |

Les données d'entraînement et de test appartiennent à l'organisateur et ne sont pas publiées.

## Exécution

```bash
pip install pandas numpy scipy scikit-learn xgboost jupyter
jupyter notebook
```

## Auteur et licence

[Achraf Abdelkebir](https://github.com/aachraf94). Code sous licence [MIT](LICENSE).
