# src/liveness_detector.py
import cv2

class LivenessDetector:
    def __init__(self, eye_cascade_path=cv2.data.haarcascades + 'haarcascade_eye.xml'):
        self.eye_cascade = cv2.CascadeClassifier(eye_cascade_path)

    def detect_eyes(self, face_image_gray):
        eyes = self.eye_cascade.detectMultiScale(face_image_gray, scaleFactor=1.1, minNeighbors=5)
        return len(eyes) >= 2

    def check_liveness(self, face_image):
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image
        return self.detect_eyes(gray)