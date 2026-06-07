print("[DEBUG] Script started...")
import os
# Set thread limits to prevent NumPy/OpenBLAS deadlock hangs on macOS
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import csv
print("[DEBUG] Importing tensorflow (this might take a few seconds)...")
import tensorflow as tf
print("[DEBUG] TensorFlow imported successfully!")

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Rescaling, RandomFlip, RandomRotation, RandomZoom

# 1. Dataset configurations
DATASET_DIR = 'dataset_balanced'
IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 32

print("Loading training dataset...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    color_mode="grayscale",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

print("Loading validation dataset...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    color_mode="grayscale",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

class_names = train_ds.class_names
print(f"Detected classes: {class_names}")

# 2. Build the exact CNN Model from the report (section 4.5) with Data Augmentation
model = Sequential([
    # Add a rescaling layer to normalize pixels to [0, 1] range as mentioned in report
    Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
    
    # Data Augmentation layers
    RandomFlip("horizontal"),
    RandomRotation(0.1),
    RandomZoom(0.1),
    
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    
    Flatten(),
    Dense(128, activation='relu'),
    Dense(7, activation='softmax') # 7 classes
])

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 3. Train the model
EPOCHS = 30
print("Calculating class weights to handle dataset imbalance...")
class_counts = {i: 0 for i in range(len(class_names))}
for _, labels in train_ds:
    for label in labels.numpy():
        idx = list(label).index(max(label))
        class_counts[idx] += 1

print(f"Dataset class distribution: {class_counts}")
total_samples = sum(class_counts.values())
num_classes = len(class_names)
class_weights = {}
for idx in range(num_classes):
    count = class_counts[idx]
    if count > 0:
        class_weights[idx] = total_samples / (num_classes * count)
    else:
        class_weights[idx] = 1.0

print(f"Calculated class weights: {class_weights}")

# Early stopping callback
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

print("Starting CNN training with class weights...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[early_stopping]
)

# 4. Save the trained model
model_name = 'cnn_model.h5'
model.save(model_name)
print(f"Model successfully saved as '{model_name}'!")

# 5. Save training history to CSV using built-in csv module (no pandas/numpy dependency)
history_file = 'cnn_training_history.csv'
try:
    with open(history_file, 'w', newline='') as f:
        writer = csv.writer(f)
        # Write header
        keys = list(history.history.keys())
        writer.writerow(keys)
        # Write rows
        rows = zip(*[history.history[k] for k in keys])
        writer.writerows(rows)
    print(f"Training performance history successfully saved as '{history_file}'!")
except Exception as e:
    print(f"Error saving history to CSV: {e}")
