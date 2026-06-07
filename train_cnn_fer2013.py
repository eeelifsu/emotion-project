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
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Rescaling

# 1. Dataset configurations
TRAIN_DIR = 'fer2013/train'
VAL_DIR = 'fer2013/test'
IMG_HEIGHT = 48
IMG_WIDTH = 48
BATCH_SIZE = 32

print("Loading training dataset from FER2013...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    color_mode="grayscale",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

print("Loading validation dataset from FER2013...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    color_mode="grayscale",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

class_names = train_ds.class_names
print(f"Detected classes: {class_names}")

# 2. Build the CNN Model (section 4.5 of thesis proposal)
model = Sequential([
    Rescaling(1./255, input_shape=(IMG_HEIGHT, IMG_WIDTH, 1)),
    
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

# Early stopping callback
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# 3. Train the model
EPOCHS = 30
print("Starting CNN training on FER2013...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stopping]
)

# 4. Save the trained model
model_name = 'cnn_model_fer2013.h5'
model.save(model_name)
print(f"Model successfully saved as '{model_name}'!")

# 5. Save training history to CSV
history_file = 'cnn_fer2013_training_history.csv'
try:
    with open(history_file, 'w', newline='') as f:
        writer = csv.writer(f)
        keys = list(history.history.keys())
        writer.writerow(keys)
        rows = zip(*[history.history[k] for k in keys])
        writer.writerows(rows)
    print(f"Training performance history successfully saved as '{history_file}'!")
except Exception as e:
    print(f"Error saving history to CSV: {e}")
