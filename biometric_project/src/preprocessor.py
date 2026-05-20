# src/preprocessor.py
import cv2
import numpy as np

class Preprocessor:
    @staticmethod
    def preprocess_face(img, size=(92,112)):
        img = cv2.resize(img, size)
        img = cv2.equalizeHist(img)
        img = img.astype(np.float32) / 255.0
        return img

    @staticmethod
    def preprocess_fingerprint(img, size=(256,256)):
        img = cv2.resize(img, size)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img = clahe.apply(img)
        img = img.astype(np.float32) / 255.0
        return img

    @staticmethod
    def preprocess_batch(images, modality):
        if modality == 'face':
            return [Preprocessor.preprocess_face(img) for img in images]
        elif modality == 'fingerprint':
            return [Preprocessor.preprocess_fingerprint(img) for img in images]
        else:
            raise ValueError(f"Unknown modality: {modality}")