import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates Structural Similarity Index (SSIM) between two images.
    
    Args:
        img1: First image.
        img2: Second image.
        
    Returns:
        SSIM score.
    """
    # Ensure images are in the same format
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions.")
    
    # Convert to grayscale if needed, or specify channel_axis
    if img1.ndim == 3:
        return ssim(img1, img2, channel_axis=2, data_range=255)
    else:
        return ssim(img1, img2, data_range=255)

def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates Peak Signal-to-Noise Ratio (PSNR) between two images.
    
    Args:
        img1: First image.
        img2: Second image.
        
    Returns:
        PSNR score in dB.
    """
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions.")
        
    return psnr(img1, img2, data_range=255)

def calculate_frame_difference(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates the mean absolute difference between two images.
    
    Args:
        img1: First image.
        img2: Second image.
        
    Returns:
        Mean absolute difference.
    """
    return np.mean(np.abs(img1.astype(np.float32) - img2.astype(np.float32)))

def calculate_mse(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates Mean Squared Error (MSE) between two images.
    
    Args:
        img1: First image.
        img2: Second image.
        
    Returns:
        MSE score.
    """
    if img1.shape != img2.shape:
        raise ValueError("Input images must have the same dimensions.")
        
    return np.mean((img1.astype(np.float32) - img2.astype(np.float32)) ** 2)

def calculate_rmse(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates Root Mean Squared Error (RMSE) between two images.
    
    Args:
        img1: First image.
        img2: Second image.
        
    Returns:
        RMSE score.
    """
    return np.sqrt(calculate_mse(img1, img2))

def calculate_mae(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates Mean Absolute Error (MAE) between two images.
    
    Args:
        img1: First image.
        img2: Second image.
        
    Returns:
        MAE score.
    """
    return calculate_frame_difference(img1, img2)

def calculate_lpips(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates LPIPS-like perceptual metric using TensorFlow/Keras VGG16.
    
    Args:
        img1: First image (H, W, C), [0, 255].
        img2: Second image (H, W, C), [0, 255].
        
    Returns:
        Perceptual distance score.
    """
    import tensorflow as tf
    from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
    from tensorflow.keras.models import Model
    
    # Initialize VGG model (cached)
    if not hasattr(calculate_lpips, 'model'):
        # Use VGG16 and extract features from multiple layers to mimic LPIPS
        # LPIPS uses layers: relu1_2, relu2_2, relu3_3, relu4_3, relu5_3
        # In Keras VGG16: block1_conv2, block2_conv2, block3_conv3, block4_conv3, block5_conv3
        vgg = VGG16(include_top=False, weights='imagenet', input_shape=(None, None, 3))
        layer_names = ['block1_conv2', 'block2_conv2', 'block3_conv3', 'block4_conv3', 'block5_conv3']
        outputs = [vgg.get_layer(name).output for name in layer_names]
        calculate_lpips.model = Model(inputs=vgg.input, outputs=outputs)
        
    model = calculate_lpips.model
    
    # Preprocess
    def preprocess(img):
        img = img.astype(np.float32)
        img = np.expand_dims(img, axis=0)
        img = preprocess_input(img) # VGG16 preprocessing
        return img
        
    t1 = preprocess(img1)
    t2 = preprocess(img2)
    
    # Get features
    feats1 = model(t1)
    feats2 = model(t2)
    
    # Calculate distance (mean squared error between features, averaged across layers)
    # Note: Official LPIPS learns weights for these differences. 
    # Here we use a simplified unweighted version (often called "Perceptual Loss" or "VGG Loss")
    dist = 0.0
    for f1, f2 in zip(feats1, feats2):
        # Normalize features (cosine distance equivalent if normalized) or just MSE
        # LPIPS paper normalizes across channel dim then takes L2
        
        # Normalize by channel
        norm1 = tf.nn.l2_normalize(f1, axis=-1)
        norm2 = tf.nn.l2_normalize(f2, axis=-1)
        
        # MSE of normalized features
        diff = (norm1 - norm2) ** 2
        dist += tf.reduce_mean(diff)
        
    return float(dist)
