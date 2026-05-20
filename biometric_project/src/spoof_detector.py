# src/spoof_detector.py
import cv2
import numpy as np

class SpoofDetector:
    @staticmethod
    def create_spoof_image(image, blur_kernel=5, noise_std=0.05):
        blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)
        noisy = blurred + np.random.normal(0, noise_std, blurred.shape)
        return np.clip(noisy, 0, 1)