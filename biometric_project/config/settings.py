# config/settings.py
# config/settings.py
import os
import cv2  

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data')
OUTPUT_PATH = os.path.join(BASE_DIR, 'outputs')

# (rest of your file continues unchanged...)
# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data')
OUTPUT_PATH = os.path.join(BASE_DIR, 'outputs')

# Image sizes
FACE_SIZE = (92, 112)
FP_SIZE = (256, 256)

# Feature extraction
LBP_P = 8          # number of neighbors for LBP
LBP_R = 1          # radius for LBP
GABOR_FREQS = [0.1, 0.2]
GABOR_THETAS = [0, 45, 90, 135]   # in degrees

# Enrollment
ENROLL_PER_USER = 3

# Fusion weights
FACE_WEIGHT = 0.6
FP_WEIGHT = 0.4

# Template protection
BIOHASH_BITS = 512
BIOHASH_THRESHOLD = 0.5

# Matching thresholds
DEFAULT_THRESHOLD = 0.7

# Liveness detection
EYE_CASCADE_PATH = cv2.data.haarcascades + 'haarcascade_eye.xml'  # OpenCV will resolve