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

# Chargement du détecteur de visage Haar Cascade
detecteur_visage = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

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

# Extraction des visages dans une image
def extraire_visages(img):
    try:
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        visages = detecteur_visage.detectMultiScale(gris, 1.2, 5, minSize=(20, 20))
        return visages
    except Exception:
        return []

# Identifier le visage via le modèle KNN
def identifier_visage(tableau_visage):
    modele = joblib.load('static/modele/modele_reconnaissance.pkl')
    return modele.predict(tableau_visage)

# Entraîner le modèle avec les visages enregistrés
def entrainer_modele():
    visages = []
    etiquettes = []
    utilisateurs = os.listdir('static/utilisateurs')
    for utilisateur in utilisateurs:
        dossier_user = f'static/utilisateurs/{utilisateur}'
        if os.path.isdir(dossier_user):
            for image in os.listdir(dossier_user):
                if image.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img = cv2.imread(f'{dossier_user}/{image}')
                    if img is not None:
                        visage_redimensionne = cv2.resize(img, (50, 50))
                        visages.append(visage_redimensionne.ravel())
                        etiquettes.append(utilisateur)
    if len(visages) > 0:
        knn = KNeighborsClassifier(n_neighbors=min(5, len(visages)))
        knn.fit(np.array(visages), etiquettes)
        joblib.dump(knn, 'static/modele/modele_reconnaissance.pkl')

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

# Generator pour le flux vidéo webcam directement dans le navigateur
def generer_flux_video():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success or frame is None:
            break
        visages = extraire_visages(frame)
        if len(visages) > 0:
            (x, y, w, h) = visages[0]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            if 'modele_reconnaissance.pkl' in os.listdir('static/modele'):
                try:
                    visage = cv2.resize(frame[y:y+h, x:x+w], (50, 50))
                    personne_identifiee = identifier_visage(visage.reshape(1, -1))[0]
                    ajouter_presence(personne_identifiee)
                    cv2.putText(frame, f'{personne_identifiee}', (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                except Exception:
                    pass
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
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

    print(f"[CAMERA] Démarrage de la capture pour {nom} ({identifiant})...")
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        visages = extraire_visages(frame)
        for (x, y, w, h) in visages:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            if j % 5 == 0:
                chemin = f"{dossier_images}/{nom}_{i}.jpg"
                cv2.imwrite(chemin, frame[y:y+h, x:x+w])
                print(f"[CAMERA] Photo #{i+1}/{nb_images} enregistrée")
                i += 1
            j += 1
        if j == nb_images * 5:
            print("[CAMERA] 30 photos enregistrées avec succès.")
            break
    cap.release()

    print("Entraînement du modèle...")
    entrainer_modele()

    noms, ids, heures, total = extraire_presence()
    return render_template('home.html', names=noms, rolls=ids, times=heures, l=total,
                           totalreg=nombre_utilisateurs(), datetoday2=date_affichage,
                           mess=f"Utilisateur '{nom}' ajouté avec succès (30 photos capturées).")

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
