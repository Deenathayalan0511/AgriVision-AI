# 🌾 Rice Leaf Disease Detection Using YOLOv8

A web application built with FastAPI and YOLOv8 that detects rice leaf diseases from uploaded images and recommends suitable fertilizers.

## 🚀 Features

- Upload rice leaf images
- Detect diseases using YOLOv8
- Display predicted image with bounding boxes
- Recommend fertilizers based on the detected disease
- FastAPI backend with Jinja2 templates

## 🛠 Technologies Used

- Python
- FastAPI
- YOLOv8 (Ultralytics)
- OpenCV
- Jinja2
- HTML
- Bootstrap

## 📂 Project Structure

```text
rice-leaf-disease-detection/
│── main.py
│── best.pt
│── requirements.txt
│── templates/
│── uploads/
│── predictions/
│── .gitignore
│── README.md
```

## ▶️ Installation

```bash
git clone https://github.com/yourusername/rice-leaf-disease-detection.git

cd rice-leaf-disease-detection

python -m venv venv

venv\Scripts\activate

pip install -r requirements.txt

uvicorn main:app --reload
```

Open:

```
http://127.0.0.1:8000
```
## 📸 Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Upload Image

![Upload Page](screenshots/result2.png)

### Disease Detection Result

![Detection Result](screenshots/result3.png)

### Bounding Box Prediction

![Prediction](screenshots/result3.png)