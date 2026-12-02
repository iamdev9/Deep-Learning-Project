import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.applications import VGG16

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
IMAGE_SIZE = 224

def build_mri_model(num_classes=len(CLASS_NAMES)):
    base_model = VGG16(weights='imagenet', 
                       include_top=False, 
                       input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    
    base_model.trainable = False 

    model = Sequential([
        base_model,
        Flatten(),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.2),
        Dense(num_classes, activation='softmax')
    ])
    
    print("✅ Model architecture built successfully.")
    return model

def load_model_weights(model, weights_path="model_demo.keras"):
    if not os.path.exists(weights_path):
        print(f"⚠️ Error: Weights file not found at {weights_path}")
        return None
        
    try:
        model.load_weights(weights_path)
        print("✅ Model weights loaded successfully!")
        return model
    except Exception as e:
        print(f"⚠️ Error loading weights from {weights_path}:")
        print(e)
        return None