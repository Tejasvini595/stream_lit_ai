"""
Data Loader for AI vs Real Image Detection
Handles dataset loading, face detection, preprocessing, and train/test splitting
"""

import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class DataLoader:
    def __init__(self, data_path="data/"):
        self.data_path = data_path
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.scaler = StandardScaler()
        
    def create_dummy_dataset(self, n_samples=1000):
        """Create dummy dataset for testing purposes"""
        print("Creating dummy dataset for testing...")
        
        # Create dummy features (simulating extracted features)
        np.random.seed(42)
        n_features = 200  # Approximate number of features from feature extractor
        
        # Generate synthetic features that might distinguish AI vs Real
        real_features = np.random.normal(0, 1, (n_samples//2, n_features))
        ai_features = np.random.normal(0.2, 1.1, (n_samples//2, n_features))  # Slightly different distribution
        
        # Add some distinguishing patterns
        # AI images might have different texture patterns
        ai_features[:, :50] += np.random.normal(0.5, 0.3, (n_samples//2, 50))
        # Real images might have more natural variations
        real_features[:, 50:100] += np.random.exponential(0.2, (n_samples//2, 50))
        
        features = np.vstack([real_features, ai_features])
        labels = np.hstack([np.zeros(n_samples//2), np.ones(n_samples//2)])
        
        return features, labels
    
    def detect_face(self, image):
        """Detect and extract the largest face from image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None
        
        # Return the largest face
        largest_face = max(faces, key=lambda x: x[2] * x[3])
        x, y, w, h = largest_face
        
        # Extract face region with some padding
        padding = int(min(w, h) * 0.2)
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(image.shape[1], x + w + padding)
        y2 = min(image.shape[0], y + h + padding)
        
        return image[y1:y2, x1:x2]
    
    def load_dataset(self, real_folder="real", ai_folder="ai_generated", max_samples_per_class=5000):
        """Load dataset from folders"""
        real_path = os.path.join(self.data_path, real_folder)
        ai_path = os.path.join(self.data_path, ai_folder)
        
        if not os.path.exists(real_path) or not os.path.exists(ai_path):
            print(f"Dataset folders not found. Using dummy dataset.")
            return self.create_dummy_dataset()
        
        print(f"Loading real dataset (max {max_samples_per_class} samples per class)...")
        
        image_paths = []
        labels = []
        
        # Load real images
        if os.path.exists(real_path):
            files = [f for f in os.listdir(real_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
            # Randomly sample for better representation
            import random
            random.shuffle(files)
            for filename in files[:max_samples_per_class]:
                full_path = os.path.abspath(os.path.join(real_path, filename))
                if os.path.exists(full_path):
                    image_paths.append(full_path)
                    labels.append(0)  # 0 for real
        
        # Load AI-generated images
        if os.path.exists(ai_path):
            files = [f for f in os.listdir(ai_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
            # Randomly sample for better representation
            import random
            random.shuffle(files)
            for filename in files[:max_samples_per_class]:
                full_path = os.path.abspath(os.path.join(ai_path, filename))
                if os.path.exists(full_path):
                    image_paths.append(full_path)
                    labels.append(1)  # 1 for AI-generated
        
        if len(image_paths) == 0:
            print("No images found in dataset folders. Using dummy dataset.")
            return self.create_dummy_dataset()
        
        print(f"Found {len(image_paths)} images ({len([l for l in labels if l == 0])} real, {len([l for l in labels if l == 1])} AI)")
        
        return image_paths, np.array(labels)
    
    def preprocess_image(self, image_path):
        """Preprocess a single image"""
        try:
            image = cv2.imread(image_path)
            if image is None:
                return None
            
            # Detect and extract face
            face = self.detect_face(image)
            if face is None:
                # If no face detected, use center crop
                h, w = image.shape[:2]
                size = min(h, w)
                start_h = (h - size) // 2
                start_w = (w - size) // 2
                face = image[start_h:start_h+size, start_w:start_w+size]
            
            # Resize to standard size
            face = cv2.resize(face, (256, 256))
            
            # Normalize
            face = face.astype(np.float32) / 255.0
            
            return face
            
        except Exception as e:
            print(f"Error preprocessing {image_path}: {e}")
            return None
    
    def prepare_data(self, feature_extractor=None, test_size=0.2, random_state=42, max_samples_per_class=5000):
        """Prepare data for training"""
        print("Preparing dataset...")
        
        # Load dataset
        data, labels = self.load_dataset(max_samples_per_class=max_samples_per_class)
        
        if isinstance(data, np.ndarray):
            # Dummy dataset case
            features = data
        else:
            # Real dataset case
            if feature_extractor is None:
                raise ValueError("Feature extractor required for real dataset")
            
            print("Extracting features from images...")
            features = []
            valid_labels = []
            
            for i, image_path in enumerate(data):
                feature_vector = feature_extractor.extract_features(image_path)
                if feature_vector is not None:
                    features.append(feature_vector)
                    valid_labels.append(labels[i])
                
                if (i + 1) % 100 == 0:
                    print(f"Processed {i + 1}/{len(data)} images")
            
            features = np.array(features)
            labels = np.array(valid_labels)
        
        print(f"Dataset shape: {features.shape}")
        print(f"Real samples: {np.sum(labels == 0)}, AI samples: {np.sum(labels == 1)}")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            features, labels, test_size=test_size, random_state=random_state, stratify=labels
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def prepare_single_image(self, image_path, feature_extractor):
        """Prepare a single image for prediction"""
        feature_vector = feature_extractor.extract_features(image_path)
        if feature_vector is None:
            return None
        
        # Scale the features using the fitted scaler
        feature_vector = feature_vector.reshape(1, -1)
        feature_vector_scaled = self.scaler.transform(feature_vector)
        
        return feature_vector_scaled
    
    def create_sample_data_structure(self):
        """Create sample data structure for user reference"""
        sample_structure = f"""
        {self.data_path}/
        ├── real/                  # Real face images
        │   ├── real_face_001.jpg
        │   ├── real_face_002.jpg
        │   └── ...
        └── ai_generated/          # AI-generated face images
            ├── ai_face_001.jpg
            ├── ai_face_002.jpg
            └── ...
        """
        
        print("Expected data structure:")
        print(sample_structure)
        
        # Create directories if they don't exist
        os.makedirs(os.path.join(self.data_path, "real"), exist_ok=True)
        os.makedirs(os.path.join(self.data_path, "ai_generated"), exist_ok=True)
        
        return sample_structure
