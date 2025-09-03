# Real-Time Multi-Model Detection (Flask + YOLO + Mediapipe + DeepFace)

This project is a **real-time computer vision web app** built with **Flask** (Python backend) and a simple **HTML/JS frontend**.  

It can detect:

- **Objects/species** using YOLOv8  
- **Hand pose & gestures** using MediaPipe  
- **Age & Gender** using DeepFace  
- **Facial Expressions (Emotion)** using DeepFace  

---

## 🚀 Features

- Live **Webcam** or **Image Upload** support  
- Object detection with bounding boxes (YOLOv8)  
- Hand **skeleton tracking** + **gesture recognition** (e.g., ✊ Fist, 👍 Thumbs Up, ✌️ Victory, 🤘 Rock, 👌 OK, etc.)  
- Face analysis:
  - **Age**
  - **Gender**
  - **Emotion (Facial Expression)**
- All detections shown **in real time** on the browser  
- Easy to extend with new models  

---

## 📂 Project Structure


project/
│
├── app.py # Flask backend (Python)
├── templates/
│ └── index.html # Frontend HTML + JS
├── static/
│ └── style.css # Styling
├── yolov8n.pt # YOLO model weights (downloaded automatically)
└── README.md # Documentation


---

## ⚙️ Installation

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/your-repo.git
cd your-repo

2️⃣ Create Virtual Environment (Recommended)
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

3️⃣ Install Requirements
pip install flask opencv-python-headless numpy ultralytics deepface mediapipe
⚠️ If DeepFace requires TensorFlow, install:
pip install tensorflow

Usage

Open the app in your browser.

Choose Webcam or Upload Image.

The system will detect:

Objects (YOLOv8)

Hand poses & gestures (MediaPipe)

Age, Gender, Emotion (DeepFace)

Results (labels, boxes, skeletons) are shown live on the video feed.

✋ Supported Gestures

✊ Fist

🖐️ Open Palm

☝️ Pointing

✌️ Victory

👍 Thumbs Up

🤙 Call Me

🤘 Rock

👌 OK

👉 Gun

Three fingers ✋3

Four fingers ✋4


📦 Model Files

YOLOv8n (lightweight object detection)

DeepFace auto-downloads required weights:

facial_expression_model_weights.h5
gender_model_weights.h5
age_model_weights.h5

Mediapipe Hands is included with the library

No need to manually download most models – they are auto-handled by libraries.

📜 License

MIT License – feel free to use and modify.

🙌 Credits

1] YOLOv8
2] Mediapipe
3] DeepFace
4] Flask + OpenCV + NumPy


---

👉 This `README.md` explains **installation, usage, gestures, and models** so anyone can set up your project.  

Do you want me to also include **screenshots / demo images** section (with placeholders) so your README looks more attractive?
