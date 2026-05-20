# src/data_loader.py
import os
import cv2
import numpy as np

class DataLoader:
    def __init__(self, root_path):
        self.root_path = root_path

    def load_images(self, modality):
        """Load images from root_path/modality/userX/imageY.ext"""
        path = os.path.join(self.root_path, modality)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Data path not found: {path}")
        images = []
        labels = []
        for user_folder in os.listdir(path):
            user_path = os.path.join(path, user_folder)
            if not os.path.isdir(user_path):
                continue
            try:
                user_id = int(user_folder.replace('user', ''))
            except:
                continue
            for filename in os.listdir(user_path):
                img_path = os.path.join(user_path, filename)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    images.append(img)
                    labels.append(user_id)
        return images, labels

def generate_dummy_data(self, modality, num_users=5, images_per_user=5, img_size=(100,100)):
    path = os.path.join(self.root_path, modality)
    os.makedirs(path, exist_ok=True)
    print(f"Generating dummy {modality} data at: {path}")
    for u in range(1, num_users+1):
        user_path = os.path.join(path, f'user{u}')
        os.makedirs(user_path, exist_ok=True)
        for i in range(images_per_user):
            fake = np.random.randint(0, 255, img_size, dtype=np.uint8)
            file_path = os.path.join(user_path, f'{i}.png')
            success = cv2.imwrite(file_path, fake)
            if not success:
                print(f"Warning: Failed to write {file_path}")
    print(f"✅ Generated dummy {modality} data for {num_users} users.")
    # Verify
    total_files = sum(len(files) for _, _, files in os.walk(path) if files)
    print(f"   Total files created: {total_files}")