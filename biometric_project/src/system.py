# src/system.py
import numpy as np
from .data_loader import DataLoader
from .preprocessor import Preprocessor
from .feature_extractor import FeatureExtractorFactory
from .matcher import Matcher
from .fusion import ScoreFusion
from .evaluator import Evaluator
from .template_protection import BioHash

class BiometricSystem:
    def __init__(self, config):
        self.config = config
        self.data_loader = DataLoader(config['data_path'])
        self.preprocessor = Preprocessor()
        self.face_extractor = FeatureExtractorFactory.get_extractor(
            'face', P=config['lbp_p'], R=config['lbp_r'])
        self.fp_extractor = FeatureExtractorFactory.get_extractor(
            'fingerprint', frequencies=config['gabor_freqs'], 
            thetas=[np.deg2rad(t) for t in config['gabor_thetas']])
        self.matcher = Matcher()
        self.fusion = ScoreFusion([config['face_weight'], config['fp_weight']])
        self.evaluator = Evaluator()
        self.biohash = BioHash(num_bits=config['biohash_bits'], threshold=config['biohash_threshold'])
        self.enroll_face = None
        self.enroll_fp = None
        self.enroll_labels = None

    def enroll(self, face_imgs, face_lbls, fp_imgs, fp_lbls):
        # Preprocess
        face_proc = self.preprocessor.preprocess_batch(face_imgs, 'face')
        fp_proc = self.preprocessor.preprocess_batch(fp_imgs, 'fingerprint')
        # Extract features
        face_feats = np.array([self.face_extractor.extract(img) for img in face_proc])
        fp_feats = np.array([self.fp_extractor.extract(img) for img in fp_proc])
        # Split enrollment (first N per user)
        enroll_per_user = self.config['enroll_per_user']
        enroll_face = []
        enroll_fp = []
        enroll_labels = []
        for u in range(1, max(face_lbls)+1):
            idx = np.where(np.array(face_lbls) == u)[0]
            if len(idx) < enroll_per_user:
                continue
            enroll_idx = idx[:enroll_per_user]
            for ei in enroll_idx:
                enroll_face.append(face_feats[ei])
                enroll_fp.append(fp_feats[ei])
                enroll_labels.append(u)
        self.enroll_face = np.array(enroll_face)
        self.enroll_fp = np.array(enroll_fp)
        self.enroll_labels = np.array(enroll_labels)
        print(f"Enrolled {len(enroll_labels)} templates from {len(set(enroll_labels))} users.")

    def authenticate(self, face_img, fp_img, threshold=None):
        # Preprocess
        face_proc = self.preprocessor.preprocess_face(face_img)
        fp_proc = self.preprocessor.preprocess_fingerprint(fp_img)
        # Extract
        face_feat = self.face_extractor.extract(face_proc)
        fp_feat = self.fp_extractor.extract(fp_proc)
        # Match
        face_scores = self.matcher.match_all(self.enroll_face, [face_feat], self.matcher.cosine_similarity)
        fp_scores = self.matcher.match_all(self.enroll_fp, [fp_feat], self.matcher.euclidean_to_similarity)
        # Fuse
        fused = self.fusion.fuse([face_scores, fp_scores])
        best_score = fused[0]
        best_user = self.enroll_labels[np.argmax(face_scores)]
        if threshold is None:
            threshold = self.config.get('default_threshold', 0.7)
        if best_score >= threshold:
            return best_user, best_score
        else:
            return None, best_score