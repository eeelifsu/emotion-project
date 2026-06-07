import os
# Set thread limits to prevent NumPy/OpenBLAS deadlock hangs on macOS
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
import cv2
import numpy as np
import tensorflow as tf

# 1. Select which model to use:
# 'cnn'            -> Custom CNN trained on Custom Dataset
# 'mobilenet'      -> MobileNetV2 trained on Custom Dataset
# 'cnn_fer2013'    -> Custom CNN trained on FER2013 Dataset
# 'mobilenet_fer2013' -> MobileNetV2 trained on FER2013 Dataset
MODEL_TYPE = 'cnn_fer2013' # Choose from 'cnn', 'mobilenet', 'cnn_fer2013', 'mobilenet_fer2013'

MODEL_CONFIGS = {
    'cnn': {
        'path': 'cnn_model.tflite',
        'img_size': (48, 48),
        'color_mode': 'grayscale'
    },
    'mobilenet': {
        'path': 'mobilenet_model.tflite',
        'img_size': (96, 96),
        'color_mode': 'rgb'
    },
    'cnn_fer2013': {
        'path': 'cnn_model_fer2013.tflite',
        'img_size': (48, 48),
        'color_mode': 'grayscale'
    },
    'mobilenet_fer2013': {
        'path': 'mobilenet_model_fer2013.tflite',
        'img_size': (96, 96),
        'color_mode': 'rgb'
    }
}

if MODEL_TYPE not in MODEL_CONFIGS:
    print(f"Error: Invalid MODEL_TYPE '{MODEL_TYPE}'. Choose from {list(MODEL_CONFIGS.keys())}")
    exit(1)

config = MODEL_CONFIGS[MODEL_TYPE]
TFLITE_MODEL_PATH = config['path']

# Verify if model exists
if not os.path.exists(TFLITE_MODEL_PATH):
    print(f"Error: {TFLITE_MODEL_PATH} not found. Please train and convert the model first.")
    exit(1)

print(f"Loading TFLite model: {TFLITE_MODEL_PATH}...")
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_shape = input_details[0]['shape'] # (1, 48, 48, 1) or (1, 224, 224, 3)
input_dtype = input_details[0]['dtype']

print(f"Model loaded successfully! Input Shape: {input_shape}")

# Class list matching the dataset folders alphabetically
EMOTION_CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

EMOTION_COLORS = {
    'Happy': (0, 255, 0),      # Green
    'Sad': (255, 0, 0),        # Blue
    'Neutral': (150, 150, 150),# Gray
    'Angry': (0, 0, 255),      # Red
    'Surprise': (0, 255, 255), # Yellow
    'Fear': (255, 0, 255),     # Purple
    'Disgust': (0, 128, 128),  # Teal/Olive
}

# Try camera index 0 first, then 1
cap = None
for index in [0, 1]:
    temp_cap = cv2.VideoCapture(index)
    if temp_cap.isOpened():
        cap = temp_cap
        print(f"Webcam successfully opened at index {index}")
        break

if cap is None or not cap.isOpened():
    print("Error: Could not open webcam at index 0 or 1.")
    exit(1)

FMD = FaceMeshDetector()

# taking video frame by frame
while cap.isOpened():
    rt, frame = cap.read()
    if not rt:
        break
    frame = cv2.resize(frame, (720, 480))
    real_frame = frame.copy()

    # Draw the face mesh on the frame
    img, faces = FMD.findFaceMesh(frame)
    
    if faces:
        face = faces[0]
        
        # Calculate bounding box of the face from FaceMesh landmarks
        x_coords = [pt[0] for pt in face]
        y_coords = [pt[1] for pt in face]
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)

        # Add padding around the cropped face
        h, w, _ = frame.shape
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)

        # Crop the face from the original clean frame
        face_img = real_frame[y_min:y_max, x_min:x_max]

        if face_img.size > 0:
            try:
                # Preprocess image depending on model specifications
                img_size = config['img_size']
                color_mode = config['color_mode']
                
                if color_mode == 'grayscale':
                    gray_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
                    resized_face = cv2.resize(gray_face, img_size)
                    input_data = resized_face.astype(np.float32)
                    input_data = np.expand_dims(input_data, axis=(0, -1)) # (1, H, W, 1)
                else:
                    rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
                    resized_face = cv2.resize(rgb_face, img_size)
                    input_data = resized_face.astype(np.float32)
                    input_data = np.expand_dims(input_data, axis=0) # (1, H, W, 3)

                # Set input tensor
                interpreter.set_tensor(input_details[0]['index'], input_data)
                
                # Run prediction
                interpreter.invoke()
                
                # Get prediction results
                scores = interpreter.get_tensor(output_details[0]['index'])[0]
                pred_idx = np.argmax(scores)
                emotion = EMOTION_CLASSES[pred_idx]
                confidence = scores[pred_idx] * 100
                
                # Get corresponding BGR color
                color = EMOTION_COLORS.get(emotion, (0, 255, 0))
                
                # Draw bounding box on the mesh frame
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color, 2)
                
                # Draw emotion text and confidence on the mesh frame
                text = f"{emotion} {confidence:.1f}%"
                cv2.putText(frame, text, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # --- LIVE EMOTION PANEL (HUD) OVERLAY ---
                # Create semi-transparent overlay
                overlay = frame.copy()
                cv2.rectangle(overlay, (10, 80), (260, 330), (15, 15, 15), -1) # Dark panel background
                cv2.rectangle(overlay, (10, 80), (260, 330), color, 1)        # Colored panel border
                cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
                
                # Title
                cv2.putText(frame, f"{MODEL_TYPE.upper()} PROBABILITIES", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                
                # Draw list of emotions with live progress bars
                y_offset = 135
                for emo_name, score_val in zip(EMOTION_CLASSES, scores):
                    emo_color = EMOTION_COLORS.get(emo_name, (255, 255, 255))
                    
                    # Draw text label
                    cv2.putText(frame, emo_name, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
                    
                    # Draw bar background
                    cv2.rectangle(frame, (100, y_offset - 8), (200, y_offset + 2), (40, 40, 40), -1)
                    
                    # Draw progress fill
                    fill_width = int(score_val * 100)
                    if fill_width > 0:
                        cv2.rectangle(frame, (100, y_offset - 8), (100 + fill_width, y_offset + 2), emo_color, -1)
                        
                    # Draw score text
                    cv2.putText(frame, f"{score_val*100:.1f}%", (210, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.35, emo_color, 1, cv2.LINE_AA)
                    
                    y_offset += 25
                    
            except Exception as e:
                print("Prediction error:", e)

    # Stack the original frame on the left and the mesh/emotion frame on the right
    all_frames = cvzone.stackImages([real_frame, frame], 2, 0.80)
    cv2.imshow(f'Orijinal ve Custom {MODEL_TYPE.upper()} TFLite Model', all_frames)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
