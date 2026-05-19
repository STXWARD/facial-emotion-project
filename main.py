import cv2
import time
from utils.emotion_detector import EmotionDetector
from utils.logger import EmotionLogger


def main():
    print("Loading model... (first run downloads ~50MB - please wait)")
    detector = EmotionDetector()
    logger = EmotionLogger()
    print("Model loaded. Opening webcam...")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n" + "=" * 55)
    print("   FACIAL EMOTION RECOGNITION  -  LIVE")
    print("=" * 55)
    print("  Q = Quit   |   S = Save Screenshot   |   L = Toggle Log")
    print("=" * 55 + "\n")

    frame_count = 0
    process_every = 5
    last_results = []
    logging_enabled = False
    fps, fps_t0 = 0, time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)

        if frame_count % process_every == 0:
            frame, last_results = detector.process_frame(frame)
            if logging_enabled:
                for r in last_results:
                    logger.log(r['emotion'], r['confidence'])
        else:
            for r in last_results:
                x, y, w, h = r['box']
                color = detector.EMOTION_COLORS.get(r['emotion'], (255, 255, 255))
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = f"{r['emotion'].upper()}  {r['confidence']:.1f}%"
                cv2.putText(frame, label, (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        frame_count += 1
        if frame_count % 30 == 0:
            fps = 30 / (time.time() - fps_t0)
            fps_t0 = time.time()

        cv2.rectangle(frame, (0, 0), (frame.shape[1], 35), (0, 0, 0), -1)
        status = f"FPS: {fps:.1f}  |  Faces: {len(last_results)}  |  Log: {'ON' if logging_enabled else 'OFF'}"
        cv2.putText(frame, status, (10, 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

        h = frame.shape[0]
        cv2.rectangle(frame, (0, h - 28), (frame.shape[1], h), (0, 0, 0), -1)
        cv2.putText(frame, "Q: Quit   S: Screenshot   L: Toggle Log",
                    (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        cv2.imshow('Facial Emotion Recognition', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s') and last_results:
            path = logger.save_screenshot(frame, last_results[0]['emotion'])
            print(f"[saved] {path}")
        elif key == ord('l'):
            logging_enabled = not logging_enabled
            print(f"[log] {'ON' if logging_enabled else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == '__main__':
    main()