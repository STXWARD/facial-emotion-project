import csv
import os
from datetime import datetime
import cv2


class EmotionLogger:
    def __init__(self, log_path='logs/emotions.csv'):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        if not os.path.exists(log_path):
            with open(log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['timestamp', 'emotion', 'confidence'])

    def log(self, emotion, confidence):
        with open(self.log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                emotion,
                round(float(confidence), 2)
            ])

    def save_screenshot(self, frame, emotion, save_dir='static/screenshots'):
        os.makedirs(save_dir, exist_ok=True)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        path = os.path.join(save_dir, f"{emotion}_{ts}.png")
        cv2.imwrite(path, frame)
        return path