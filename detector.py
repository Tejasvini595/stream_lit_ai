"""
AI Image Detector - Main Detection Pipeline
Provides probability score, confidence level, and human-readable explanations
"""

import numpy as np
import joblib
import time
import os
from feature_extractor import FeatureExtractor
from data_loader import DataLoader
import warnings
warnings.filterwarnings('ignore')

class AIImageDetector:
    def __init__(self, models_dir="models/"):
        self.models_dir = models_dir
        self.feature_extractor = FeatureExtractor()
        self.data_loader = DataLoader()
        self.model = None
        self.model_name = None
        self.scaler = None
        
    def load_model(self, model_name="best_model"):
        """Load a trained model"""
        if model_name == "best_model":
            model_path = os.path.join(self.models_dir, "best_model.joblib")
            if os.path.exists(model_path):
                model_info = joblib.load(model_path)
                self.model = model_info['best_model']
                self.model_name = model_info['best_model_name']
            else:
                raise FileNotFoundError("Best model not found. Train models first.")
        else:
            model_path = os.path.join(self.models_dir, f"{model_name}_model.joblib")
            if os.path.exists(model_path):
                self.model = joblib.load(model_path)
                self.model_name = model_name
            else:
                raise FileNotFoundError(f"Model {model_name} not found.")
        
        # Load the scaler
        scaler_path = os.path.join(self.models_dir, "scaler.joblib")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        else:
            print("Warning: Scaler not found. Features may not be properly normalized.")
        
        print(f"Loaded model: {self.model_name}")
    
    def predict_image(self, image_path):
        """
        Predict if an image is AI-generated or real
        
        Returns:
        - probability: float between 0.0 and 1.0 (likelihood of AI generation)
        - confidence: str ('Low', 'Medium', 'High')
        - explanation: str (human-readable explanation)
        """
        start_time = time.time()
        
        if self.model is None:
            raise ValueError("No model loaded. Call load_model() first.")
        
        try:
            # Extract features
            features = self.feature_extractor.extract_features(image_path)
            if features is None:
                return None, None, "Could not extract features from image"
            
            # Prepare features
            features = features.reshape(1, -1)
            
            # Scale features if scaler is available
            if self.scaler is not None:
                features = self.scaler.transform(features)
            
            # Get prediction probability
            probabilities = self.model.predict_proba(features)[0]
            ai_probability = probabilities[1]  # Probability of AI-generated
            
            # Determine confidence level
            confidence = self._get_confidence_level(probabilities)
            
            # Generate explanation
            explanation = self._generate_explanation(ai_probability, confidence, features)
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            print(f"Processing time: {processing_time:.2f} seconds")
            
            return ai_probability, confidence, explanation
            
        except Exception as e:
            return None, None, f"Error during prediction: {str(e)}"
    
    def _get_confidence_level(self, probabilities):
        """Determine confidence level based on prediction probabilities"""
        max_prob = np.max(probabilities)
        
        if max_prob >= 0.9:
            return "High"
        elif max_prob >= 0.7:
            return "Medium"
        else:
            return "Low"
    
    def _generate_explanation(self, ai_probability, confidence, features):
        """Generate human-readable explanation for the prediction"""
        
        if ai_probability > 0.7:
            decision = "likely AI-generated"
            reasons = self._analyze_ai_indicators(features)
        elif ai_probability < 0.3:
            decision = "likely real"
            reasons = self._analyze_real_indicators(features)
        else:
            decision = "uncertain classification"
            reasons = ["The image shows mixed characteristics", 
                      "Some features suggest AI generation while others indicate authenticity"]
        
        explanation = f"This image is {decision} (probability: {ai_probability:.3f}). "
        explanation += f"Confidence level: {confidence}. "
        
        if reasons:
            explanation += "Key indicators: " + "; ".join(reasons[:3]) + "."
        
        return explanation
    
    def _analyze_ai_indicators(self, features):
        """Analyze features that suggest AI generation"""
        indicators = []
        
        # Simplified analysis based on feature statistics
        feature_mean = np.mean(features)
        feature_std = np.std(features)
        
        if feature_std < 0.5:
            indicators.append("unusually uniform texture patterns")
        
        if feature_mean > 1.0:
            indicators.append("artificial frequency domain characteristics")
        
        # Check for specific ranges that might indicate AI artifacts
        if np.any(features > 3.0):
            indicators.append("presence of potential AI artifacts")
        
        if len(indicators) == 0:
            indicators.append("statistical patterns consistent with AI generation")
        
        return indicators
    
    def _analyze_real_indicators(self, features):
        """Analyze features that suggest real image"""
        indicators = []
        
        feature_std = np.std(features)
        feature_range = np.ptp(features)
        
        if feature_std > 1.0:
            indicators.append("natural texture variation")
        
        if feature_range > 5.0:
            indicators.append("realistic dynamic range")
        
        # Check for characteristics typical of real photos
        if np.any(features < -2.0):
            indicators.append("authentic lighting characteristics")
        
        if len(indicators) == 0:
            indicators.append("statistical patterns consistent with real photography")
        
        return indicators
    
    def batch_predict(self, image_paths):
        """Predict multiple images"""
        results = []
        
        print(f"Processing {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths):
            probability, confidence, explanation = self.predict_image(image_path)
            
            results.append({
                'image_path': image_path,
                'ai_probability': probability,
                'confidence': confidence,
                'explanation': explanation
            })
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1}/{len(image_paths)} images")
        
        return results
    
    def get_model_info(self):
        """Get information about the loaded model"""
        if self.model is None:
            return "No model loaded"
        
        info = f"Model: {self.model_name}\\n"
        info += f"Model type: {type(self.model).__name__}\\n"
        
        if hasattr(self.model, 'feature_importances_'):
            top_features = np.argsort(self.model.feature_importances_)[-5:]
            info += f"Top 5 important features: {top_features}\\n"
        
        return info
    
    def benchmark_performance(self, image_path, n_runs=5):
        """Benchmark prediction performance"""
        times = []
        
        print(f"Benchmarking performance with {n_runs} runs...")
        
        for i in range(n_runs):
            start_time = time.time()
            self.predict_image(image_path)
            end_time = time.time()
            times.append(end_time - start_time)
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        
        print(f"Average processing time: {avg_time:.3f} ± {std_time:.3f} seconds")
        print(f"Meets <60s requirement: {'Yes' if avg_time < 60 else 'No'}")
        
        return avg_time, std_time
