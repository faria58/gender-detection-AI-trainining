import os
import cv2
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import tensorflow as tf

# Initialize empty lists
data = []
failed_images = []

# Set the correct path
utkface_path = r"C:\Users\Notebook\Desktop\k230_gender_detection\data\UTKFace"

# Process images with error handling
for img_name in os.listdir(utkface_path):
    try:
        # Skip non-image files
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        # Split filename with error handling
        parts = img_name.split('_')
        if len(parts) < 4:
            print(f"Skipping malformed filename: {img_name}")
            continue

        age, gender, _, _ = parts

        # Read image with full path
        img_path = os.path.join(utkface_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read image {img_name}")
            failed_images.append(img_name)
            continue

        img = cv2.resize(img, (128, 128))  # Resize for K230
        data.append({"image": img, "gender": int(gender)})

    except Exception as e:
        print(f"Error processing {img_name}: {str(e)}")
        failed_images.append(img_name)

# Convert to DataFrame
df = pd.DataFrame(data)

# Check if we have data
if len(df) == 0:
    raise ValueError("No valid images were processed!")

# Prepare data for training
X = np.array([x for x in df["image"].values])  # Convert to numpy array
y = np.array(df["gender"].values)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Build model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    MaxPooling2D((2, 2)),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')  # Binary classification (male/female)
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# Train model
history = model.fit(X_train, y_train,
                    epochs=10,
                    validation_data=(X_test, y_test))

# Save models
model.save("gender_detection.h5")

# Convert to TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open("gender_detection_float.tflite", "wb") as f:
    f.write(tflite_model)

# Quantized model
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quant_model = converter.convert()
with open("gender_detection_quant.tflite", "wb") as f:
    f.write(tflite_quant_model)

print("\nProcessing complete!")
print(f"Successfully processed {len(df)} images")
print(f"Failed to process {len(failed_images)} images")
if failed_images:
    print("Failed images:", failed_images)