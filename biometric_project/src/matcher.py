# src/matcher.py
import numpy as np

class Matcher:
    @staticmethod
    def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

    @staticmethod
    def euclidean_distance(a, b):
        return np.linalg.norm(a - b)

    @staticmethod
    def euclidean_to_similarity(a, b):
        return 1 / (1 + Matcher.euclidean_distance(a, b))

    @staticmethod
    def hamming_similarity(a, b):
        return 1 - np.mean(a != b)

    @staticmethod
    def match_all(enroll_features, probe_features, sim_func):
        scores = []
        for probe in probe_features:
            best = max([sim_func(probe, enroll) for enroll in enroll_features])
            scores.append(best)
        return np.array(scores)