# 🎭 Masked Face Recognition System using YOLOv8 + ArcFace + FastAPI

A real-time Masked Face Recognition System capable of detecting faces, identifying whether a person is wearing a mask, and recognizing registered users using ArcFace facial embeddings.

This project combines YOLOv8 for face and mask detection with ArcFace for facial recognition and exposes the functionality through a FastAPI backend.

---

# Features

- Face Detection using YOLOv8
- Mask Detection
- ArcFace Face Recognition
- User Registration API
- Face Recognition API
- MongoDB Integration
- FastAPI REST API
- Swagger Documentation
- Frontend Integration Ready
- Automatic Embedding Generation
- Multi-user Recognition

---

# Technology Stack

## Backend

- Python
- FastAPI
- Uvicorn

## AI / Computer Vision

- YOLOv8
- ArcFace (InsightFace)
- OpenCV
- NumPy
- ONNX Runtime

## Database

- MongoDB
- PyMongo

## Frontend

- HTML
- CSS
- JavaScript

---

# Project Structure

```
MaskedFaceRecognition
│
├── backend
│   ├── routes
│   │      register.py
│   │      recognize.py
│   │
│   ├── database.py
│   └── main.py
│
├── detection
│      detector.py
│      face_detector.py
│      mask_detector.py
│
├── embeddings
│      embeddings.pkl
│
├── frontend
│      index.html
│      style.css
│      script.js
│
├── images
│      registered
│
├── models
│
├── register.py
├── recognize.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# System Workflow

```
User Uploads Image
          │
          ▼
FastAPI API Receives Image
          │
          ▼
YOLO Face Detection
          │
          ▼
YOLO Mask Detection
          │
          ▼
Crop Face
          │
          ▼
ArcFace Embedding
          │
          ▼
Compare with Registered Embeddings
          │
          ▼
Return

Name
Confidence
Mask Status
Bounding Box
```

---

# Installation

## Clone Repository

```bash
git clone <repository-url>
cd MaskedFaceRecognition
```

---

## Create Virtual Environment

Windows

```bash
python -m venv venv
```

Activate

```bash
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Start MongoDB

Make sure MongoDB Server is running.

---

## Run Backend

```bash
python -m uvicorn backend.main:app --reload
```

Backend runs at

```
http://127.0.0.1:8000
```

Swagger API

```
http://127.0.0.1:8000/docs
```

---

# Register User API

## Endpoint

```
POST /register/
```

Input

- Name
- Face Image

Example Response

```json
{
    "message": "User Registered Successfully",
    "user_id": "Manasa"
}
```

---

# Recognize User API

## Endpoint

```
POST /recognize/
```

Input

- Face Image

Example Response

```json
{
  "detections": 1,
  "results": [
    {
      "name": "Akhil",
      "confidence": 0.9703,
      "mask": "without_mask",
      "mask_confidence": 0.9443,
      "face_confidence": 0.8956,
      "bbox": [
        297,
        122,
        564,
        446
      ]
    }
  ]
}
```

---

# Recognition Pipeline

1. Receive uploaded image
2. Detect faces using YOLO
3. Detect mask status
4. Crop detected face
5. Generate ArcFace embedding
6. Compare with stored embeddings
7. Return best matching person

---

# MongoDB

Database

```
masked_face_recognition
```

Collection

```
users
```

Stores

- User Name
- Image Path
- Registration Details

---

# API Documentation

FastAPI automatically provides interactive documentation.

Swagger UI

```
http://127.0.0.1:8000/docs
```

ReDoc

```
http://127.0.0.1:8000/redoc
```

---

# Future Improvements

- Live Webcam Recognition
- Multi-Camera Support
- Attendance Management
- Face Tracking
- Face Anti-Spoofing
- Unknown Person Alerts
- Cloud Deployment
- Role-Based Authentication
- Admin Dashboard
- Recognition Logs

---

# Performance

- Face Detection using YOLOv8
- ArcFace Recognition Accuracy
- Fast API Response
- MongoDB Storage
- Real-time Recognition

---

# Team

- Backend Developer
- Frontend Developer
- AI Model Developer
- Database Developer
- Testing & Integration

---

# License

This project is developed for educational purposes and hackathon demonstrations.
