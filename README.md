
# 🎯 Face Recognition Attendance System

## 📌 Overview
This project is a web-based attendance system that uses face recognition to automatically identify individuals and record their presence in real time.

It combines computer vision and machine learning to replace traditional attendance methods with a more efficient and contactless solution.

---

## 🚀 Features
- 👤 User registration (via webcam or image upload)  
- 🧠 Face detection and extraction  
- 🎥 Real-time face recognition using webcam  
- 🕒 Automatic attendance logging with timestamps  
- 🌐 Simple web interface built with Flask  

---

## 🛠️ Technologies Used
- Flask – Web framework  
- OpenCV – Image processing and face detection  
- Scikit-learn – Machine learning model  
- Pandas – Data handling and storage  
- NumPy – Numerical operations  

---

## 📂 Project Structure
```

Face-Recognition-Attendance-System/
│
├── app.py
├── requirements.txt
├── haarcascade_frontalface_default.xml
│
├── EXTRACTEUR/
│   ├── images_input/
│   ├── faces_output/
│   └── zz Images Recolte/
│
├── static/
│   ├── img/
│   ├── modele/
│   └── utilisateurs/
│
├── Templates/
└── Presences/

````

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/Face-Recognition-Attendance-System.git
cd Face-Recognition-Attendance-System
````

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
python app.py
```

### 4. Open in browser

```
http://127.0.0.1:5000
```

---

## 🧠 How It Works

1. Users are registered with multiple face images
2. Faces are detected and extracted using OpenCV
3. A machine learning model is trained on the dataset
4. The system recognizes faces in real time via webcam
5. Attendance is recorded automatically with timestamps

---

## 📸 Registration Methods

### 🔹 Live Registration (Webcam)

1. Click "Register New User" in the web interface
2. Enter name and ID
3. Position face in front of webcam
4. System automatically captures multiple angles
5. Faces are extracted and stored in `static/utilisateurs/`

### 🔹 Remote Registration (Image Upload)

1. Place ~30 images of a person in `EXTRACTEUR/images_input/`
2. Run the extraction script:

```bash
python EXTRACTEUR/extracteur.py
```

3. Extracted faces appear in `EXTRACTEUR/faces_output/`
4. Review and select best quality faces
5. Manually move selected faces to `static/utilisateurs/[Name_ID]/`
6. Ensure folder naming follows format: `Name_ID` (e.g., `John DOE_007`)

---

## 🎯 Model Training

After adding new users, retrain the model:

> The training script should:
>
> 1. Load all images from `static/utilisateurs/`
> 2. Extract features from faces
> 3. Train classifier
> 4. Save model to `static/modele/`

If you don't have a separate training script, the model may train automatically when the app starts.

---

## 📊 Attendance Management

### Viewing Attendance

* Attendance logs are stored in `Presences/` folder
* Each entry contains: Name, ID, Date, Time
* CSV format for easy export

### Exporting Data

```bash
cp Presences/*.csv /path/to/export/
```

---

## ⚠️ Limitations

* No database integration (file-based storage)
* Limited scalability
* Basic security (no authentication system)
* Sensitive to lighting conditions

---

## 🔮 Future Improvements

* Database integration (SQLite/MySQL)
* Deep learning-based face recognition
* Authentication system
* Deployment to cloud

---

## 📜 Disclaimer

This project is for educational purposes only. Use of facial recognition must comply with privacy and legal regulations.

---

## 👨‍💻 Author

GitHub: [@Fugaaru](https://github.com/Fugaaru)

```
