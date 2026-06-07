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
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import MobileNetV2

# 1. Dataset configurations
TRAIN_DIR = 'fer2013/train'
VAL_DIR = 'fer2013/test'
IMG_HEIGHT = 96
IMG_WIDTH = 96
BATCH_SIZE = 32

print("Loading training dataset (RGB, 96x96)...")
train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    color_mode="rgb",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

print("Loading validation dataset (RGB, 96x96)...")
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    color_mode="rgb",
    image_size=(IMG_HEIGHT, IMG_WIDTH),
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

# 2. Build MobileNetV2 Model
base_model = MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze pretrained layers
base_model.trainable = False

# Construct pipeline
model = Sequential([
    tf.keras.layers.Lambda(tf.keras.applications.mobilenet_v2.preprocess_input, input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)),
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.2),
    Dense(128, activation='relu'),
    Dense(7, activation='softmax') # 7 classes
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Early stopping
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=3, # Since it takes longer, stop faster if it plateaus
    restore_best_weights=True
)

# 3. Train model
EPOCHS = 15
print("Starting MobileNetV2 training on FER2013...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stopping]
)

# 4. Save model
model_name = 'mobilenet_model_fer2013.h5'
model.save(model_name)
print(f"Model successfully saved as '{model_name}'!")

# 5. Save training history to CSV
history_file = 'mobilenet_fer2013_training_history.csv'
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
