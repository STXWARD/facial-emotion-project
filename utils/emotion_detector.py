import cv2
from deepface import DeepFace


class EmotionDetector:
    """Uses DeepFace's MTCNN backend for both face detection and emotion prediction.
    Higher accuracy than Haar Cascade + skip backend."""

    EMOTION_COLORS = {
        'happy':    (0, 255, 0),
        'sad':      (255, 0, 0),
        'angry':    (0, 0, 255),
        'surprise': (0, 255, 255),
        'fear':     (128, 0, 128),
        'disgust':  (0, 128, 128),
        'neutral':  (200, 200, 200),
    }

    def __init__(self, backend='mtcnn'):
        """
        backend options (speed vs accuracy):
          - 'opencv'     -> fastest, lowest accuracy
          - 'ssd'        -> fast, decent accuracy
          - 'mtcnn'      -> balanced (RECOMMENDED for laptops)
          - 'retinaface' -> slowest, highest accuracy
        """
        self.backend = backend
        print(f"[EmotionDetector] Using '{backend}' backend")

    def process_frame(self, frame):
        """Detect faces + predict emotions in a single DeepFace call."""
        results = []
        try:
            analyses = DeepFace.analyze(
                frame,
                actions=['emotion'],
                enforce_detection=False,
                silent=True,
                detector_backend=self.backend
            )
            if not isinstance(analyses, list):
                analyses = [analyses]

            for a in analyses:
                region = a.get('region', {})
                x = region.get('x', 0)
                y = region.get('y', 0)
                w = region.get('w', 0)
                h = region.get('h', 0)

                # skip junk detections (whole-frame or zero-size)
                if w == 0 or h == 0:
                    continue
                if w >= frame.shape[1] - 5 and h >= frame.shape[0] - 5:
                    continue

                emotion = a['dominant_emotion']
                confidence = float(a['emotion'][emotion])

                color = self.EMOTION_COLORS.get(emotion, (255, 255, 255))
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

                label = f"{emotion.upper()}  {confidence:.1f}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x, y - th - 12), (x + tw + 8, y), color, -1)
                cv2.putText(frame, label, (x + 4, y - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

                results.append({
                    'emotion': emotion,
                    'confidence': confidence,
                    'box': (int(x), int(y), int(w), int(h))
                })
        except Exception as e:
            print(f"[process_frame] {e}")
        return frame, results