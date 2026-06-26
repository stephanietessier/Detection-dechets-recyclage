# Détection de déchets recyclables ♻️

Projet **AI for Good** en machine learning avec données imaginées.

Objectif : classifier un déchet en `plastique`, `papier_carton`, `métal`, `verre`, `organique` ou `non_recyclable`.

## Lancer le projet

```bash
pip install -r requirements.txt
python src/generate_fake_data.py
python src/train_model.py
python src/predict_sample.py
```

## Colab

Ouvrir : `notebooks/recyclable_waste_colab.ipynb`

## Fichiers

- `data/recyclable_waste_fake_dataset.csv` : données imaginées
- `src/generate_fake_data.py` : génération du dataset
- `src/train_model.py` : entraînement du modèle
- `src/predict_sample.py` : prédiction d’un exemple
- `outputs/recyclable_waste_model.joblib` : modèle entraîné
- `outputs/confusion_matrix.png` : graphique

## Variables

Poids, volume, dureté, transparence, score métallique, fibres papier, odeur organique, humidité, couleur et forme.

## Idées d’amélioration

- Utiliser de vraies images de déchets.
- Ajouter un CNN/MobileNet.
- Ajouter Streamlit ou FastAPI.
- Ajouter une carte des points de collecte.
