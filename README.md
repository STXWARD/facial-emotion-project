# Facial Emotion Detection System

An AI-powered real-time facial emotion detection project built using Python, OpenCV, and DeepFace.

---

## Features

- Real-time webcam emotion detection
- Detects:
  - Happy
  - Sad
  - Angry
  - Fear
  - Surprise
  - Neutral
  - Disgust
- Screenshot capture support
- Emotion logging to CSV
- DeepFace integration
- Multiple detector backend support (MTCNN, OpenCV, RetinaFace)

---

## Tech Stack

- Python
- OpenCV
- DeepFace
- TensorFlow
- Flask
- Pandas

---

## Project Structure

```text
facial-emotion-project/
│
├── utils/
│   ├── emotion_detector.py
│   └── logger.py
│
├── static/
│   └── screenshots/
│
├── templates/
│
├── logs/
│   └── emotions.csv
│
├── main.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/facial-emotion-project.git
cd facial-emotion-project
```

Create virtual environment:

```bash
python -m venv venv
```

Activate virtual environment:

### Windows

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

---

## Detector Backends

Supported DeepFace detector backends:

- opencv
- ssd
- mtcnn
- retinaface
- mediapipe

Current recommended backend:

```python
backend="mtcnn"
```

---

## Screenshots



Example:

- Real-time emotion detection
- Emotion confidence display
- Screenshot saving feature

---

## Future Improvements

- Emotion analytics dashboard
- AI mood-based music recommendation
- Face recognition support
- Better frontend UI
- GPU acceleration
- Real-time charts

---

## Author

Steward Jacob

---

## License

This project is for educational and research purposes.
