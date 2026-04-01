import cv2
import os

# Chargement du classificateur Haar pour la détection de visages
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Chemins des dossiers
input_folder = 'images_input'
output_folder = 'faces_output'
os.makedirs(output_folder, exist_ok=True)

# Traitement de chaque image dans le dossier d'entrée
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(input_folder, filename)
        print(f"\n[INFO] Traitement : {img_path}")

        # Chargement de l'image
        img = cv2.imread(img_path)

        # Vérification si l'image est chargée
        if img is None:
            print(f"[ERREUR] Impossible de charger l'image : {img_path}")
            continue  # ← évite l'erreur OpenCV si image non lue

        # Conversion en niveaux de gris
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Détection des visages
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

        if len(faces) == 0:
            print(f"[INFO] Aucun visage détecté dans : {filename}")
            continue

        for i, (x, y, w, h) in enumerate(faces):
            # Recadrage du visage détecté
            face_img = img[y:y+h, x:x+w]

            # Création du nom de fichier de sortie
            output_path = os.path.join(
                output_folder, f"{os.path.splitext(filename)[0]}_face{i+1}.jpg"
            )

            # Sauvegarde du visage
            success = cv2.imwrite(output_path, face_img)
            if success:
                print(f"[OK] Visage sauvegardé : {output_path}")
            else:
                print(f"[ERREUR] Échec de sauvegarde : {output_path}")
