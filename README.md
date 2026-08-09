# ⚡ SIGMA - Système Intelligent de Présence par Reconnaissance Faciale (Deep Learning)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-3.1-black.svg)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-YuNet%20%2B%20SFace-green.svg)](https://opencv.org/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-SQLAlchemy-blue.svg)](https://www.postgresql.org/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](#)

**SIGMA** est une application web moderne de pointe permettant la prise de présence automatique par reconnaissance faciale en temps réel. Elle combine des modèles **Deep Learning ONNX (YuNet & SFace)** pour la détection et l'extraction d'embeddings 128D, un stockage **PostgreSQL**, et une interface utilisateur web au design **Glassmorphism Dark Mode**.

---

## ✨ Fonctionnalités Clés

- 🧠 **Intelligence Artificielle & Deep Learning** :
  - Détection faciale ultra-précise avec **YuNet** (insensible à la luminosité et aux angles).
  - Extraction de descripteurs faciaux 128-dimensionnels avec **SFace**.
  - Classification KNN par métrique cosinus avec détection automatique des visages non enregistrés (**"Inconnu"**).
- 📹 **Streaming Caméra en Direct (MJPEG)** :
  - Flux vidéo en direct directement intégré dans le navigateur web Chrome/Safari sans plantage système.
- 🗄️ **Base de Données Relationnelle (PostgreSQL)** :
  - Gestion des profils et horodatage des présences via **Flask-SQLAlchemy**.
  - Basculement automatique (*fallback*) vers SQLite si PostgreSQL n'est pas démarré localement.
- 🎨 **Interface Web Moderne & Responsive (UI/UX)** :
  - Style **Glassmorphism & Dark Mode** avec typographie Google Fonts (*Inter* & *Plus Jakarta Sans*).
  - Cartes d'indicateurs KPI et graphiques analytiques **Chart.js** pour suivre la répartition horaire des présences.
  - Recherche dynamique en temps réel sur les tableaux et la liste des profils.

---

## 🛠️ Stack Technique

- **Backend** : Python, Flask, Flask-SQLAlchemy, Python-dotenv
- **Computer Vision & ML** : OpenCV (YuNet, SFace ONNX), Scikit-Learn, NumPy, Joblib
- **Base de Données** : PostgreSQL / SQLite
- **Frontend** : HTML5, CSS3 Glassmorphic, Bootstrap 5, Chart.js, JavaScript (ES6)

---

## 📂 Structure du Projet

```text
SIGMA/
├── app.py                             # Serveur web Flask, logique ORM & ML
├── models/                            # Modèles Deep Learning ONNX
│   ├── face_detection_yunet_2023mar.onnx
│   └── face_recognition_sface_2021dec.onnx
├── static/
│   ├── css/style.css                  # Design System Glassmorphism Dark Mode
│   └── utilisateurs/                  # Visages 128D capturés par profil
├── Templates/
│   ├── home.html                      # Dashboard principal & Streaming Caméra
│   └── listusers.html                 # Annuaire interactif des profils
├── Presences/                         # Logs de secours CSV
├── .env.example                       # Exemple de configuration des variables d'environnement
└── requirements.txt                   # Dépendances Python
```

---

## ⚙️ Installation & Démarrage Rapide

### 1. Cloner le dépôt

```bash
git clone https://github.com/SarrMouhamadu/SIGMA-.git
cd SIGMA
```

### 2. Créer un environnement virtuel et installer les dépendances

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configurer la base de données (Optionnel)

Copiez le fichier exemple `.env.example` en `.env` :

```bash
cp .env.example .env
```

*Remarque : Si vous n'avez pas de serveur PostgreSQL actif, l'application basculera automatiquement sur une base de données locale SQLite sans configuration nécessaire.*

### 4. Lancer l'application

```bash
python app.py
```

Ouvrez votre navigateur sur **`http://127.0.0.1:5001`** !

---

## 👨‍💻 Auteurs

- **Mahmoud SARR** & **Yaya DIAO**
- Dépôt officiel GitHub : [SarrMouhamadu/SIGMA-](https://github.com/SarrMouhamadu/SIGMA-)
