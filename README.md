# TP Machine Learning — Régression linéaire (Auto MPG)

## Objectif

Ce projet met en œuvre un modèle de régression linéaire avec **TensorFlow/Keras**, entraîné sur le dataset **Auto MPG** (UCI Machine Learning Repository), et exposé via une interface web développée avec **Django**.

L'objectif est de prédire la consommation de carburant (**MPG — Miles Per Gallon**) d'un véhicule à partir de ses caractéristiques : nombre de cylindres, cylindrée, puissance, poids, accélération, année du modèle et origine (USA / Europe / Japon).

## Technologies utilisées

- **Python 3.11**
- **Django 5.2** — framework web pour l'interface utilisateur
- **TensorFlow / Keras** — construction et entraînement du modèle de régression
- **Pandas / NumPy** — chargement et traitement des données
- **Seaborn** — visualisation exploratoire (optionnelle)

## Dataset

Le dataset **Auto MPG** est chargé directement depuis le dépôt UCI :
```
http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data
```

Il contient des informations sur des automobiles de la fin des années 1970 et du début des années 1980 :

| Colonne | Description |
|---|---|
| MPG | Consommation (variable à prédire) |
| Cylinders | Nombre de cylindres |
| Displacement | Cylindrée |
| Horsepower | Puissance |
| Weight | Poids |
| Acceleration | Accélération |
| Model Year | Année du modèle |
| Origin | Origine (1 = USA, 2 = Europe, 3 = Japon) |

## Traitement des données

1. **Nettoyage** : suppression des lignes contenant des valeurs manquantes (`?` dans la colonne `Horsepower`).
2. **Encodage one-hot** : la colonne catégorielle `Origin` est transformée en trois colonnes binaires (`USA`, `Europe`, `Japan`), pour éviter d'imposer un ordre numérique arbitraire à une variable catégorielle.
3. **Séparation train/test** : 80 % des données pour l'entraînement, 20 % pour le test, avec une graine aléatoire fixe (`random_state=0`) pour la reproductibilité.

## Modèle

Le modèle est un réseau de neurones **Sequential** à une seule couche dense, ce qui correspond à une régression linéaire multi-variables :

```
Normalization → Dense(1 unité)
```

- La couche `Normalization` standardise chaque variable d'entrée (moyenne 0, écart-type 1), car les variables ont des échelles très différentes (ex. poids ~3000 vs cylindres ~4-8).
- La couche `Dense(1)` apprend une combinaison linéaire des entrées, équivalente à l'équation `y = w₁x₁ + w₂x₂ + ... + b`.

**Paramètres d'entraînement :**
- Optimiseur : Adam (`learning_rate=0.1`)
- Fonction de perte : Mean Absolute Error (MAE)
- Epochs : 100
- Validation : 20 % des données d'entraînement

## Architecture du projet

```
Tp_ml_django/
├── config/                       # Configuration Django (settings, urls)
├── regression/                   # Application Django
│   ├── ml.py                     # Chargement des données, entraînement, prédiction
│   ├── views.py                  # Logique de la vue (formulaire → prédiction)
│   ├── urls.py                   # Routes de l'application
│   ├── data/                     # Modèle entraîné sauvegardé (.keras)
│   └── templates/regression/
│       └── index.html            # Interface utilisateur
├── manage.py
└── requirements.txt
```

## Installation et exécution

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/Mac

pip install django pandas numpy seaborn tensorflow

python manage.py migrate
python manage.py runserver
```

Ouvrir ensuite : `http://127.0.0.1:8000/`

## Résultat

L'interface permet de saisir les caractéristiques d'un véhicule et affiche la consommation estimée en MPG, avec une jauge visuelle.

**Exemple de résultat obtenu :**
Pour un véhicule à 4 cylindres, 150 de cylindrée, 100 chevaux, 3000 lb, accélération 15, année 76, origine USA → **prédiction ≈ 22.84 MPG**.

## Difficultés rencontrées

- Incompatibilité initiale entre TensorFlow et Python 3.14 (trop récent) → résolu en installant Python 3.11 en parallèle et en recréant l'environnement virtuel avec cette version.
- Problème de connexion SSH au serveur EC2 fourni (clé `.pem` probablement corrompue lors d'une transmission par copier-coller plutôt qu'en fichier joint) → le projet a été testé et validé en local, puis publié sur ce dépôt GitHub pour permettre son déploiement sur le serveur.

## Auteur

Khady ka
