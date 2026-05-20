# src/evaluator.py
import numpy as np
import matplotlib.pyplot as plt

class Evaluator:
    @staticmethod
    def compute_metrics(scores, ground_truth):
        thresholds = np.linspace(np.min(scores), np.max(scores), 1000)
        far, frr = [], []
        for th in thresholds:
            decisions = (scores >= th).astype(int)
            fp = np.sum((decisions == 1) & (ground_truth == 0))
            fn = np.sum((decisions == 0) & (ground_truth == 1))
            total_imp = np.sum(ground_truth == 0)
            total_gen = np.sum(ground_truth == 1)
            far.append(fp / total_imp if total_imp > 0 else 0)
            frr.append(fn / total_gen if total_gen > 0 else 0)
        far = np.array(far)
        frr = np.array(frr)
        eer_idx = np.argmin(np.abs(far - frr))
        eer = (far[eer_idx] + frr[eer_idx]) / 2
        return thresholds, far, frr, eer

    @staticmethod
    def plot_roc(far, frr, eer, save_path=None):
        plt.figure()
        plt.plot(far, 1 - frr, linewidth=2, label=f'System (EER={eer:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Acceptance Rate (FAR)')
        plt.ylabel('Genuine Acceptance Rate (1-FRR)')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid()
        if save_path:
            plt.savefig(save_path)
        plt.show()