# src/template_protection.py
import numpy as np

class BioHash:
    def __init__(self, num_bits=512, threshold=0.5):
        self.num_bits = num_bits
        self.threshold = threshold
        self.projection_matrix = None

    def _ensure_projection(self, feature_dim):
        if self.projection_matrix is None:
            rng = np.random.RandomState(42)
            self.projection_matrix = rng.randn(feature_dim, self.num_bits)

    def hash(self, feature):
        self._ensure_projection(len(feature))
        projected = np.dot(feature, self.projection_matrix)
        return (projected > self.threshold).astype(int)

    @staticmethod
    def hamming_similarity(bits1, bits2):
        return 1 - np.mean(bits1 != bits2)

    def match_protected(self, enroll_hashes, probe_hashes):
        scores = []
        for probe in probe_hashes:
            best = max([self.hamming_similarity(probe, enroll) for enroll in enroll_hashes])
            scores.append(best)
        return np.array(scores)