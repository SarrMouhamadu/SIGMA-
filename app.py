# Auteur : Yaya Diao VS Mahmoud Sarr

import cv2
import os

# Résoudre le problème d'autorisation AVFoundation sous macOS pour OpenCV
os.environ['OPENCV_AVFOUNDATION_SKIP_AUTH'] = '1'

from flask import Flask, request, render_template, Response
from datetime import date, datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib

# Création de l'application Flask
app = Flask(__name__)

# Nombre d'images à capturer pour chaque utilisateur
nb_images = 30

# Formatage des dates
date_du_jour = date.today().strftime("%m_%d_%y")
date_affichage = date.today().strftime("%d-%B-%Y")

# Chargement des modèles Deep Learning ONNX d'OpenCV (YuNet & SFace)
detector_model = 'models/face_detection_yunet_2023mar.onnx'
sface_model = 'models/face_recognition_sface_2021dec.onnx'

detector = cv2.FaceDetectorYN.create(detector_model, '', (320, 320), 0.5, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(sface_model, '')

# Création des dossiers nécessaires
if not os.path.isdir('Presences'):
    os.makedirs('Presences')
if not os.path.isdir('static'):
    os.makedirs('static')
if not os.path.isdir('static/utilisateurs'):
    os.makedirs('static/utilisateurs')
if not os.path.isdir('static/modele'):
    os.makedirs('static/modele')
if f'Presence-{date_du_jour}.csv' not in os.listdir('Presences'):
    with open(f'Presences/Presence-{date_du_jour}.csv', 'w') as f:
        f.write('Nom,Identifiant,Heure')

# Compter le nombre total d'utilisateurs enregistrés
def nombre_utilisateurs():
    return len(os.listdir('static/utilisateurs'))

# Extraction des visages avec YuNet (Deep Learning)
def extraire_visages(img):
    try:
        h, w, _ = img.shape
        detector.setInputSize((w, h))
        _, faces = detector.detect(img)
        return faces if faces is not None else []
    except Exception:
        return []

# Extraction des embeddings 128D avec SFace
def extraire_embedding(img, face_info=None):
    try:
        if face_info is not None:
            aligned = recognizer.alignCrop(img, face_info)
            feat = recognizer.feature(aligned)
        else:
            feat = recognizer.feature(img)
        return feat.flatten()
    except Exception:
        return None

# Identifier le visage via le modèle KNN et seuil de confiance cosinus
def identifier_visage(embedding):
    modele = joblib.load('static/modele/modele_reconnaissance.pkl')
    distances, indices = modele.kneighbors([embedding], n_neighbors=1)
    distance_cosinus = distances[0][0]
    # Seuil de distance cosinus (si > 0.65, le visage n'est pas reconnu)
    if distance_cosinus > 0.65:
        return "Inconnu"
    return modele.predict([embedding])[0]

# Entraîner le modèle KNN avec les embeddings 128D
def entrainer_modele():
    embeddings = []
    etiquettes = []
    utilisateurs = os.listdir('static/utilisateurs')
    for utilisateur in utilisateurs:
        dossier_user = f'static/utilisateurs/{utilisateur}'
        if os.path.isdir(dossier_user):
            for image in os.listdir(dossier_user):
                if image.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img = cv2.imread(f'{dossier_user}/{image}')
                    if img is not None:
                        emb = extraire_embedding(img)
                        if emb is not None:
                            embeddings.append(emb)
                            etiquettes.append(utilisateur)
    if len(embeddings) > 0:
        knn = KNeighborsClassifier(n_neighbors=min(5, len(embeddings)), metric='cosine')
        knn.fit(np.array(embeddings), etiquettes)
        joblib.dump(knn, 'static/modele/modele_reconnaissance.pkl')
        print(f"[ML] Modèle KNN 128D réentraîné avec succès sur {len(embeddings)} images.")

# Extraire les données de présence du jour
def extraire_presence():
    df = pd.read_csv(f'Presences/Presence-{date_du_jour}.csv')
    return df['Nom'], df['Identifiant'], df['Heure'], len(df)

# Ajouter une présence pour un utilisateur
def ajouter_presence(nom_complet):
    try:
        nom, identifiant = nom_complet.split('_')
        heure_actuelle = datetime.now().strftime("%H:%M:%S")
        df = pd.read_csv(f'Presences/Presence-{date_du_jour}.csv')
        if int(identifiant) not in list(df['Identifiant']):
            with open(f'Presences/Presence-{date_du_jour}.csv', 'a') as f:
                f.write(f'\n{nom},{identifiant},{heure_actuelle}')
    except Exception:
        pass

# Obtenir tous les utilisateurs
def tous_utilisateurs():
    dossiers = os.listdir('static/utilisateurs')
    noms, ids = [], []
    for dossier in dossiers:
        if '_' in dossier:
            nom, id_ = dossier.split('_')
            noms.append(nom)
            ids.append(id_)
    return dossiers, noms, ids, len(dossiers)

# Supprimer un dossier utilisateur
def supprimer_dossier(dossier_utilisateur):
    if os.path.isdir(dossier_utilisateur):
        fichiers = os.listdir(dossier_utilisateur)
        for fichier in fichiers:
            os.remove(dossier_utilisateur + '/' + fichier)
        os.rmdir(dossier_utilisateur)

# Generator pour le flux vidéo webcam dans le navigateur
def generer_flux_video():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success or frame is None:
            break
        visages = extraire_visages(frame)
        if len(visages) > 0:
            for face_info in visages:
                x, y, w, h = int(face_info[0]), int(face_info[1]), int(face_info[2]), int(face_info[3])
                x, y = max(0, x), max(0, y)
                w, h = min(frame.shape[1] - x, w), min(frame.shape[0] - y, h)

                if 'modele_reconnaissance.pkl' in os.listdir('static/modele'):
                    try:
                        emb = extraire_embedding(frame, face_info)
                        if emb is not None:
                            personne = identifier_visage(emb)
                            color = (0, 255, 0) if personne != "Inconnu" else (0, 0, 255)
                            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                            if personne != "Inconnu":
                                ajouter_presence(personne)
                            cv2.putText(frame, f'{personne}', (x, y-10),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                    except Exception:
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                else:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
    cap.release()

#################### ROUTES FLASK ####################

@app.route('/')
def accueil():
    noms, ids, heures, total = extraire_presence()
    return render_template('home.html', names=noms, rolls=ids, times=heures, l=total,
                           totalreg=nombre_utilisateurs(), datetoday2=date_affichage, streaming=False)

@app.route('/video_feed')
def video_feed():
    return Response(generer_flux_video(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start', methods=['GET'])
def lancer_reconnaissance():
    noms, ids, heures, total = extraire_presence()

    if 'modele_reconnaissance.pkl' not in os.listdir('static/modele'):
        return render_template('home.html', names=noms, rolls=ids, times=heures, l=total,
                               totalreg=nombre_utilisateurs(), datetoday2=date_affichage,
                               mess='Aucun modèle entraîné trouvé. Veuillez ajouter un utilisateur.')

    return render_template('home.html', names=noms, rolls=ids, times=heures, l=total,
                           totalreg=nombre_utilisateurs(), datetoday2=date_affichage, streaming=True)

@app.route('/listusers')
def liste_utilisateurs():
    dossiers, noms, ids, total = tous_utilisateurs()
    return render_template('listusers.html', userlist=dossiers, names=noms, rolls=ids, l=total,
                           totalreg=nombre_utilisateurs(), datetoday2=date_affichage)

@app.route('/deleteuser', methods=['GET'])
def supprimer_utilisateur():
    utilisateur = request.args.get('user')
    supprimer_dossier('static/utilisateurs/' + utilisateur)

    if os.listdir('static/utilisateurs/') == []:
        if os.path.exists('static/modele/modele_reconnaissance.pkl'):
            os.remove('static/modele/modele_reconnaissance.pkl')

    try:
        entrainer_modele()
    except Exception:
        pass

    dossiers, noms, ids, total = tous_utilisateurs()
    return render_template('listusers.html', userlist=dossiers, names=noms, rolls=ids, l=total,
                           totalreg=nombre_utilisateurs(), datetoday2=date_affichage)

@app.route('/add', methods=['GET', 'POST'])
def ajouter_utilisateur():
    nom = request.form['newusername']
    identifiant = request.form['newuserid']
    dossier_images = f'static/utilisateurs/{nom}_{identifiant}'

    if not os.path.isdir(dossier_images):
        os.makedirs(dossier_images)

    i, j = 0, 0
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        noms, ids, heures, total = extraire_presence()
        return render_template('home.html', names=noms, rolls=ids, times=heures, l=total,
                               totalreg=nombre_utilisateurs(), datetoday2=date_affichage,
                               mess="Impossible d'accéder à la caméra. Vérifiez les autorisations dans Réglages Système.")

    print(f"[CAMERA] Démarrage de la capture YuNet/SFace pour {nom} ({identifiant})...")
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        visages = extraire_visages(frame)
        if len(visages) > 0:
            for face_info in visages:
                if j % 5 == 0:
                    aligned = recognizer.alignCrop(frame, face_info)
                    chemin = f"{dossier_images}/{nom}_{i}.jpg"
                    cv2.imwrite(chemin, aligned)
                    print(f"[CAMERA] Visage aligné #{i+1}/{nb_images} enregistré")
                    i += 1
                j += 1
        if j == nb_images * 5 or i >= nb_images:
            print("[CAMERA] 30 visages alignés enregistrés avec succès.")
            break
    cap.release()

    print("[ML] Entraînement du modèle KNN 128D...")
    entrainer_modele()

    noms, ids, heures, total = extraire_presence()
    return render_template('home.html', names=noms, rolls=ids, times=heures, l=total,
                           totalreg=nombre_utilisateurs(), datetoday2=date_affichage,
                           mess=f"Utilisateur '{nom}' ajouté avec succès (30 visages alignés capturés).")

if __name__ == '__main__':
    # Entraîner au démarrage si des utilisateurs existent
    if len(os.listdir('static/utilisateurs')) > 0:
        try:
            entrainer_modele()
        except Exception as e:
            print("[ML] Erreur initialisation modèle:", e)
    app.run(host='0.0.0.0', port=5001, debug=True)
