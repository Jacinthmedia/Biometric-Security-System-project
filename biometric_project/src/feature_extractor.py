# src/feature_extractor.py
import numpy as np
from skimage.feature import local_binary_pattern
from skimage.filters import gabor

class FeatureExtractor:
    def extract(self, image):
        raise NotImplementedError

class LBPFeatureExtractor(FeatureExtractor):
    def __init__(self, P=8, R=1):
        self.P = P
        self.R = R

    def extract(self, image):
        lbp = local_binary_pattern(image, self.P, self.R, method='uniform')
        bins = np.arange(0, self.P + 3)
        hist, _ = np.histogram(lbp.ravel(), bins=bins, density=True)
        return hist

class GaborFeatureExtractor(FeatureExtractor):
    def __init__(self, frequencies=[0.1, 0.2], thetas=[0, np.pi/4, np.pi/2, 3*np.pi/4]):
        self.frequencies = frequencies
        self.thetas = thetas

    def extract(self, image):
        features = []
        for freq in self.frequencies:
            for theta in self.thetas:
                real, imag = gabor(image, frequency=freq, theta=theta)
                features.append(np.mean(real))
                features.append(np.std(real))
        return np.array(features)

class FeatureExtractorFactory:
    @staticmethod
    def get_extractor(modality, **kwargs):
        if modality == 'face':
            return LBPFeatureExtractor(**kwargs)
        elif modality == 'fingerprint':
            return GaborFeatureExtractor(**kwargs)
        else:
            raise ValueError(f"Unknown modality: {modality}")