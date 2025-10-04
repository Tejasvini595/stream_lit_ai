"""
Feature Extractor for AI vs Real Image Detection
Extracts multiple types of features for robust detection:
- Texture features (LBP, GLCM)
- Frequency domain features (DCT, FFT)
- Statistical features
- Edge features
"""

import cv2
import numpy as np
from scipy import stats
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from scipy.fft import fft2, fftshift
import warnings
warnings.filterwarnings('ignore')

class FeatureExtractor:
    def __init__(self):
        self.lbp_radius = 3
        self.lbp_n_points = 24
        self.glcm_distances = [1, 2, 3]
        self.glcm_angles = [0, 45, 90, 135]
        
    def extract_features(self, image_path):
        """Extract all features from an image"""
        try:
            # Load and preprocess image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Convert to different color spaces
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            
            # Resize for consistency
            gray = cv2.resize(gray, (256, 256))
            
            features = []
            
            # 1. Texture Features (LBP)
            features.extend(self._extract_lbp_features(gray))
            
            # 2. GLCM Features
            features.extend(self._extract_glcm_features(gray))
            
            # 3. Frequency Domain Features
            features.extend(self._extract_frequency_features(gray))
            
            # 4. Statistical Features
            features.extend(self._extract_statistical_features(gray))
            
            # 5. Edge Features
            features.extend(self._extract_edge_features(gray))
            
            # 6. Color Features
            features.extend(self._extract_color_features(image, hsv, lab))
            
            # 7. Gradient Features
            features.extend(self._extract_gradient_features(gray))
            
            # 8. Skin Texture Features (AI-specific)
            features.extend(self._extract_skin_texture_features(gray))
            
            return np.array(features, dtype=np.float32)
            
        except Exception as e:
            print(f"Error extracting features from {image_path}: {e}")
            return None
    
    def _extract_lbp_features(self, gray):
        """Extract Local Binary Pattern features"""
        lbp = local_binary_pattern(gray, self.lbp_n_points, self.lbp_radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=self.lbp_n_points + 2, range=(0, self.lbp_n_points + 2))
        hist = hist.astype(float)
        hist /= (hist.sum() + 1e-7)  # Normalize
        
        # Additional LBP statistics
        lbp_stats = [
            np.mean(lbp),
            np.std(lbp),
            np.var(lbp),
            stats.skew(lbp.ravel()),
            stats.kurtosis(lbp.ravel())
        ]
        
        # Texture smoothness indicators (AI detection specific)
        lbp_smoothness = [
            np.sum(lbp == 0) / lbp.size,  # Uniform texture ratio
            len(np.unique(lbp)) / lbp.size,  # Pattern diversity
            np.std(np.bincount(lbp.ravel().astype(int))),  # Pattern distribution uniformity
        ]
        
        return list(hist) + lbp_stats + lbp_smoothness
    
    def _extract_glcm_features(self, gray):
        """Extract Gray Level Co-occurrence Matrix features"""
        # Quantize to reduce computation
        gray_quantized = (gray // 32).astype(np.uint8)
        
        features = []
        for distance in self.glcm_distances:
            for angle in np.radians(self.glcm_angles):
                try:
                    glcm = graycomatrix(gray_quantized, [distance], [angle], 
                                     levels=8, symmetric=True, normed=True)
                    
                    # Extract GLCM properties
                    features.extend([
                        graycoprops(glcm, 'contrast')[0, 0],
                        graycoprops(glcm, 'dissimilarity')[0, 0],
                        graycoprops(glcm, 'homogeneity')[0, 0],
                        graycoprops(glcm, 'energy')[0, 0],
                        graycoprops(glcm, 'correlation')[0, 0],
                    ])
                except:
                    features.extend([0, 0, 0, 0, 0])
        
        return features
    
    def _extract_frequency_features(self, gray):
        """Extract frequency domain features"""
        # FFT features
        f_transform = fft2(gray)
        f_shift = fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        # DCT features
        dct = cv2.dct(np.float32(gray))
        
        features = [
            # FFT features
            np.mean(magnitude_spectrum),
            np.std(magnitude_spectrum),
            np.max(magnitude_spectrum),
            np.min(magnitude_spectrum),
            
            # DCT features
            np.mean(dct),
            np.std(dct),
            np.max(dct),
            np.min(dct),
            
            # High frequency content
            np.sum(magnitude_spectrum[magnitude_spectrum.shape[0]//4:3*magnitude_spectrum.shape[0]//4,
                                    magnitude_spectrum.shape[1]//4:3*magnitude_spectrum.shape[1]//4]),
            
            # DCT high frequency content
            np.sum(dct[dct.shape[0]//2:, dct.shape[1]//2:])
        ]
        
        return features
    
    def _extract_statistical_features(self, gray):
        """Extract statistical features"""
        features = [
            np.mean(gray),
            np.std(gray),
            np.var(gray),
            stats.skew(gray.ravel()),
            stats.kurtosis(gray.ravel()),
            np.median(gray),
            np.percentile(gray, 25),
            np.percentile(gray, 75),
            np.min(gray),
            np.max(gray),
            np.ptp(gray),  # Peak to peak
        ]
        
        # Histogram features
        hist, _ = np.histogram(gray, bins=32, range=(0, 256))
        hist = hist.astype(float) / (hist.sum() + 1e-7)
        features.extend(hist)
        
        return features
    
    def _extract_edge_features(self, gray):
        """Extract edge-based features"""
        # Sobel edges
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        
        # Canny edges
        canny = cv2.Canny(gray, 50, 150)
        
        # Laplacian
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        
        # Laplacian variance for AI smoothness detection
        laplacian_variance = np.var(laplacian)  # Key metric for AI detection
        
        features = [
            # Sobel features
            np.mean(sobel_magnitude),
            np.std(sobel_magnitude),
            np.sum(sobel_magnitude > np.mean(sobel_magnitude)),
            
            # Canny features
            np.sum(canny > 0) / (canny.shape[0] * canny.shape[1]),  # Edge density
            
            # Laplacian features (AI-specific)
            np.mean(np.abs(laplacian)),
            np.std(laplacian),
            laplacian_variance,  # Critical for detecting AI smoothness
            np.var(laplacian),
        ]
        
        return features
    
    def _extract_color_features(self, bgr, hsv, lab):
        """Extract color-based features"""
        features = []
        
        # BGR features
        for channel in range(3):
            channel_data = bgr[:, :, channel]
            features.extend([
                np.mean(channel_data),
                np.std(channel_data),
                stats.skew(channel_data.ravel()),
                stats.kurtosis(channel_data.ravel())
            ])
        
        # HSV features
        for channel in range(3):
            channel_data = hsv[:, :, channel]
            features.extend([
                np.mean(channel_data),
                np.std(channel_data)
            ])
        
        # LAB features
        for channel in range(3):
            channel_data = lab[:, :, channel]
            features.extend([
                np.mean(channel_data),
                np.std(channel_data)
            ])
        
        return features
    
    def _extract_gradient_features(self, gray):
        """Extract gradient-based features"""
        # Gradient magnitude and direction
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        magnitude = np.sqrt(grad_x**2 + grad_y**2)
        direction = np.arctan2(grad_y, grad_x)
        
        features = [
            np.mean(magnitude),
            np.std(magnitude),
            np.mean(direction),
            np.std(direction),
            np.sum(magnitude > np.percentile(magnitude, 90)) / magnitude.size,  # Strong gradient ratio
        ]
        
        return features
    
    def _extract_skin_texture_features(self, gray):
        """Extract skin-specific texture features for AI detection"""
        # High-frequency texture analysis for pore detection
        # Apply Gaussian blur and subtract to get high-frequency components
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
        high_freq = gray.astype(np.float32) - blurred.astype(np.float32)
        
        # Pore-like structure detection
        kernel = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
        pore_response = cv2.filter2D(gray, cv2.CV_64F, kernel)
        
        # Texture regularity (AI faces tend to be too regular)
        texture_variance = np.var(high_freq)
        pore_density = np.sum(pore_response > np.percentile(pore_response, 95)) / pore_response.size
        
        # Microstructure analysis
        local_variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # AI-specific smoothness detection
        # Modern AI tends to over-smooth certain areas
        smoothness_ratio = np.mean(high_freq == 0) / high_freq.size
        
        # Unnatural gradient consistency (AI artifacts)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_uniformity = np.std(np.sqrt(grad_x**2 + grad_y**2))
        
        # Perfect symmetry detection (AI tends to be too symmetric)
        height, width = gray.shape
        left_half = gray[:, :width//2]
        right_half = cv2.flip(gray[:, width//2:], 1)
        if left_half.shape == right_half.shape:
            symmetry_score = np.corrcoef(left_half.ravel(), right_half.ravel())[0,1]
        else:
            symmetry_score = 0
        
        features = [
            texture_variance,
            pore_density,
            local_variance,
            np.std(high_freq),
            np.mean(np.abs(pore_response)),
            smoothness_ratio,  # NEW
            gradient_uniformity,  # NEW  
            symmetry_score  # NEW
        ]
        
        return features
    
    def get_feature_names(self):
        """Get names of all extracted features"""
        feature_names = []
        
        # LBP features
        feature_names.extend([f'lbp_hist_{i}' for i in range(self.lbp_n_points + 2)])
        feature_names.extend(['lbp_mean', 'lbp_std', 'lbp_var', 'lbp_skew', 'lbp_kurtosis'])
        feature_names.extend(['lbp_uniform_ratio', 'lbp_pattern_diversity', 'lbp_pattern_uniformity'])
        
        # GLCM features
        for distance in self.glcm_distances:
            for angle in self.glcm_angles:
                feature_names.extend([
                    f'glcm_contrast_d{distance}_a{angle}',
                    f'glcm_dissimilarity_d{distance}_a{angle}',
                    f'glcm_homogeneity_d{distance}_a{angle}',
                    f'glcm_energy_d{distance}_a{angle}',
                    f'glcm_correlation_d{distance}_a{angle}'
                ])
        
        # Frequency features
        feature_names.extend([
            'fft_mean', 'fft_std', 'fft_max', 'fft_min',
            'dct_mean', 'dct_std', 'dct_max', 'dct_min',
            'fft_high_freq', 'dct_high_freq'
        ])
        
        # Statistical features
        feature_names.extend([
            'gray_mean', 'gray_std', 'gray_var', 'gray_skew', 'gray_kurtosis',
            'gray_median', 'gray_q25', 'gray_q75', 'gray_min', 'gray_max', 'gray_ptp'
        ])
        feature_names.extend([f'hist_{i}' for i in range(32)])
        
        # Edge features
        feature_names.extend([
            'sobel_mean', 'sobel_std', 'sobel_strong_edges',
            'canny_edge_density', 'laplacian_mean', 'laplacian_std', 'laplacian_var'
        ])
        
        # Color features
        for color in ['b', 'g', 'r']:
            feature_names.extend([f'{color}_mean', f'{color}_std', f'{color}_skew', f'{color}_kurtosis'])
        for color in ['h', 's', 'v']:
            feature_names.extend([f'{color}_mean', f'{color}_std'])
        for color in ['l', 'a', 'b']:
            feature_names.extend([f'lab_{color}_mean', f'lab_{color}_std'])
        
        # Gradient features
        feature_names.extend([
            'grad_mag_mean', 'grad_mag_std', 'grad_dir_mean', 'grad_dir_std', 'strong_grad_ratio'
        ])
        
        # Skin texture features (AI-specific)
        feature_names.extend([
            'skin_texture_variance', 'skin_pore_density', 'skin_local_variance', 
            'skin_high_freq_std', 'skin_pore_response', 'skin_smoothness_ratio',
            'skin_gradient_uniformity', 'skin_symmetry_score'
        ])
        
        return feature_names
