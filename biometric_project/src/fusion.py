# src/fusion.py
import numpy as np

class ScoreFusion:
    def __init__(self, weights):
        self.weights = np.array(weights)

    def fuse(self, scores_list):
        scores_list = np.array(scores_list)
        normalized = []
        for scores in scores_list:
            if scores.max() != scores.min():
                norm = (scores - scores.min()) / (scores.max() - scores.min())
            else:
                norm = scores
            normalized.append(norm)
        fused = np.dot(self.weights, normalized)
        return fused