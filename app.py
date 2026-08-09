# Auteur : Yaya Diao VS Mahmoud Sarr

import cv2
import os
from dotenv import load_dotenv

# Chargement des variables d'environnement depuis le fichier .env
load_dotenv()

# Résoudre le problème d'autorisation AVFoundation sous macOS pour OpenCV
os.environ['OPENCV_AVFOUNDATION_SKIP_AUTH'] = '1'

from flask import Flask, request, render_template, Response, jsonify
from flask_sqlalchemy import SQLAlchemy
from datetime import date, datetime
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import pandas as pd
import joblib

# Création de l'application Flask
app = Flask(__name__)

# Vérification et sélection intelligente du backend BDD (PostgreSQL ou SQLite)
def get_working_database_uri():
    db_url = os.getenv('DATABASE_URL', 'postgresql://postgres:postgres@localhost:5432/sigma_db')
    if db_url.startswith('postgresql'):
        try:
            from sqlalchemy import create_engine
            engine = create_engine(db_url, connect_args={'connect_timeout': 2})
            conn = engine.connect()
            conn.close()
            print(f"[DB] Connexion PostgreSQL établie avec succès ({db_url}).")
            return db_url
        except Exception as e:
            print(f"[DB] PostgreSQL non disponible localement ({e}). Basculement automatique vers SQLite (sqlite:///sigma.db).")
            return 'sqlite:///sigma.db'
    return db_url

# Configuration de la base de données
app.config['SQLALCHEMY_DATABASE_URI'] = get_working_database_uri()
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'sigma_secret_key_2026')

db = SQLAlchemy(app)

# ==================== MODÈLES ORM SQLALCHEMY ====================

class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.String(50), unique=True, nullable=False)
    name = db.Column(db.String(100), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    attendances = db.relationship('Attendance', backref='user', lazy=True, cascade="all, delete-orphan")

class Attendance(db.Model):
    __tablename__ = 'attendances'
    id = db.Column(db.Integer, primary_key=True)
    user_db_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=True)
    user_custom_id = db.Column(db.String(50), nullable=False)
    user_name = db.Column(db.String(100), nullable=False)
    date_str = db.Column(db.String(20), nullable=False)
    time_str = db.Column(db.String(20), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

# Initialisation et synchronisation de la base de données
def init_db():
    with app.app_context():
        db.create_all()
        print("[DB] Tables de la base de données initialisées avec succès.")

        # Synchronisation des utilisateurs physiques vers la base de données
        try:
            utilisateurs = os.listdir('static/utilisateurs')
            for u in utilisateurs:
                if '_' in u:
                    nom, uid = u.split('_')
                    existing = User.query.filter_by(user_id=str(uid)).first()
                    if not existing:
                        new_user = User(user_id=str(uid), name=nom)
                        db.session.add(new_user)
            db.session.commit()
        except Exception as e:
            print("[DB] Erreur synchronisation utilisateurs:", e)

# ==================== LOGIQUE RECONNAISSANCE & ML ====================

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
    with app.app_context():
        try:
            return User.query.count()
        except Exception:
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

# Extraire les données de présence du jour depuis la base de données
def extraire_presence():
    with app.app_context():
        try:
            today_atts = Attendance.query.filter_by(date_str=date_du_jour).all()
            noms = [a.user_name for a in today_atts]
            ids = [a.user_custom_id for a in today_atts]
            heures = [a.time_str for a in today_atts]
            return noms, ids, heures, len(today_atts)
        except Exception:
            df = pd.read_csv(f'Presences/Presence-{date_du_jour}.csv')
            return df['Nom'], df['Identifiant'], df['Heure'], len(df)

# Ajouter une présence pour un utilisateur dans la base de données
def ajouter_presence(nom_complet):
    with app.app_context():
        try:
            nom, identifiant = nom_complet.split('_')
            heure_actuelle = datetime.now().strftime("%H:%M:%S")
            
            existing = Attendance.query.filter_by(user_custom_id=str(identifiant), date_str=date_du_jour).first()
            if not existing:
                user_obj = User.query.filter_by(user_id=str(identifiant)).first()
                user_db_id = user_obj.id if user_obj else None
                new_att = Attendance(
                    user_db_id=user_db_id,
                    user_custom_id=str(identifiant),
                    user_name=nom,
                    date_str=date_du_jour,
                    time_str=heure_actuelle
                )
                db.session.add(new_att)
                db.session.commit()
                print(f"[DB] Présence enregistrée pour {nom} ({identifiant}) à {heure_actuelle}")

                # Rétrocompatibilité CSV
                if f'Presence-{date_du_jour}.csv' in os.listdir('Presences'):
                    with open(f'Presences/Presence-{date_du_jour}.csv', 'a') as f:
                        f.write(f'\n{nom},{identifiant},{heure_actuelle}')
        except Exception as e:
            print("[DB] Erreur ajout présence:", e)

# Obtenir tous les utilisateurs depuis la base de données
def tous_utilisateurs():
    with app.app_context():
        try:
            users_db = User.query.all()
            if len(users_db) > 0:
                dossiers = [f"{u.name}_{u.user_id}" for u in users_db]
                noms = [u.name for u in users_db]
                ids = [u.user_id for u in users_db]
                return dossiers, noms, ids, len(users_db)
        except Exception:
            pass
        
        dossiers = os.listdir('static/utilisateurs')
        noms, ids = [], []
        for dossier in dossiers:
            if '_' in dossier:
                nom, id_ = dossier.split('_')
                noms.append(nom)
                ids.append(id_)
        return dossiers, noms, ids, len(dossiers)

# Supprimer un dossier utilisateur et son entrée en BDD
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

@app.route('/api/stats')
def api_stats():
    with app.app_context():
        try:
            today_atts = Attendance.query.filter_by(date_str=date_du_jour).all()
            total_users = User.query.count()

            hourly_counts = {}
            for att in today_atts:
                if att.time_str:
                    hour = att.time_str.split(':')[0] + 'h'
                    hourly_counts[hour] = hourly_counts.get(hour, 0) + 1

            labels = list(hourly_counts.keys()) if hourly_counts else ["08h", "09h", "10h", "11h", "12h"]
            values = list(hourly_counts.values()) if hourly_counts else [0, 0, 0, 0, 0]

            return jsonify({
                'success': True,
                'total_users': total_users,
                'today_attendances': len(today_atts),
                'labels': labels,
                'values': values
            })
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)})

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
    if utilisateur and '_' in utilisateur:
        with app.app_context():
            try:
                nom, uid = utilisateur.split('_')
                user_obj = User.query.filter_by(user_id=str(uid)).first()
                if user_obj:
                    db.session.delete(user_obj)
                    db.session.commit()
            except Exception as e:
                print("[DB] Erreur suppression utilisateur BDD:", e)

    supprimer_dossier('static/utilisateurs/' + utilisateur)

    if len(User.query.all()) == 0:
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

    # Ajouter l'utilisateur dans la BDD s'il n'existe pas
    with app.app_context():
        try:
            existing = User.query.filter_by(user_id=str(identifiant)).first()
            if not existing:
                new_u = User(user_id=str(identifiant), name=nom)
                db.session.add(new_u)
                db.session.commit()
        except Exception as e:
            print("[DB] Erreur création utilisateur BDD:", e)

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
                           mess=f"Utilisateur '{nom}' (ID: {identifiant}) enregistré en BDD et 30 visages capturés.")

if __name__ == '__main__':
    # Initialisation de la base de données
    init_db()

    # Entraîner au démarrage si des utilisateurs existent
    if len(os.listdir('static/utilisateurs')) > 0:
        try:
            entrainer_modele()
        except Exception as e:
            print("[ML] Erreur initialisation modèle:", e)

    app.run(host='0.0.0.0', port=5001, debug=True)
