import sys
import os
import cv2
import numpy as np

# Add current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import settings
from src.data_loader import DataLoader
from src.system import BiometricSystem

def main():
    print("=== Biometric System Starting ===")
    
    config = {
        'data_path': settings.DATA_PATH,
        'face_size': settings.FACE_SIZE,
        'fp_size': settings.FP_SIZE,
        'lbp_p': settings.LBP_P,
        'lbp_r': settings.LBP_R,
        'gabor_freqs': settings.GABOR_FREQS,
        'gabor_thetas': settings.GABOR_THETAS,
        'face_weight': settings.FACE_WEIGHT,
        'fp_weight': settings.FP_WEIGHT,
        'biohash_bits': settings.BIOHASH_BITS,
        'biohash_threshold': settings.BIOHASH_THRESHOLD,
        'default_threshold': settings.DEFAULT_THRESHOLD,
        'enroll_per_user': settings.ENROLL_PER_USER,
    }
    
    system = BiometricSystem(config)
    loader = DataLoader(settings.DATA_PATH)
    
    # ---- STEP 1: Load or generate data ----
    print("Loading biometric data...")
    face_imgs, face_lbls = [], []
    fp_imgs, fp_lbls = [], []
    
    try:
        face_imgs, face_lbls = loader.load_images('face')
        fp_imgs, fp_lbls = loader.load_images('fingerprint')
        print(f"Loaded {len(face_imgs)} face images from {len(set(face_lbls)) if face_lbls else 0} users")
        print(f"Loaded {len(fp_imgs)} fingerprint images from {len(set(fp_lbls)) if fp_lbls else 0} users")
    except FileNotFoundError:
        print("Data folder not found. Generating dummy data...")
    
    # ---- STEP 2: Generate dummy data if missing ----
    if len(face_imgs) == 0 or len(fp_imgs) == 0:
        print("No images found. Generating dummy data...")
        loader.generate_dummy_data('face')
        loader.generate_dummy_data('fingerprint')
        # Reload
        face_imgs, face_lbls = loader.load_images('face')
        fp_imgs, fp_lbls = loader.load_images('fingerprint')
        print(f"After generation: {len(face_imgs)} face images, {len(fp_imgs)} fingerprint images")
    
    # ---- STEP 3: Safety check ----
    if len(face_imgs) == 0 or len(fp_imgs) == 0:
        print("\n❌ ERROR: No images available for enrollment. Check your data folder.")
        print(f"Expected data at: {settings.DATA_PATH}\\face\\ and {settings.DATA_PATH}\\fingerprint\\")
        return
    
    # ---- STEP 4: Enroll users ----
    print("\nEnrolling users...")
    try:
        system.enroll(face_imgs, face_lbls, fp_imgs, fp_lbls)
    except ValueError as e:
        print(f"❌ Enrollment failed: {e}")
        return
    
    # ---- STEP 5: Test authentication ----
    print("\nTesting authentication...")
    try:
        test_face = face_imgs[3] if len(face_imgs) > 3 else face_imgs[0]
        test_fp = fp_imgs[3] if len(fp_imgs) > 3 else fp_imgs[0]
        user, score = system.authenticate(test_face, test_fp)
        if user is not None:
            print(f"✅ Authenticated as user {user} with score {score:.3f}")
        else:
            print(f"❌ Access denied (score {score:.3f})")
    except Exception as e:
        print(f"❌ Authentication error: {e}")

if __name__ == "__main__":
    main()