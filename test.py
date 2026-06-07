import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
import cv2
import numpy as np

# Monkeypatch urllib.request for hsemotion_onnx package
import urllib.request
import urllib
urllib.request = urllib.request

try:
    from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
except ImportError:
    print("Error: hsemotion-onnx package not installed. Please run:")
    print("pip install hsemotion-onnx")
    exit(1)

# Initialize HSEmotion recognizer (pre-trained 8-emotion classifier)
try:
    print("Initializing Emotion Recognizer...")
    fer = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf')
    print("Emotion Recognizer initialized successfully!")
except Exception as e:
    print(f"Error initializing HSEmotion: {e}")
    print("Please make sure you have internet access on first run to download the model.")
    exit(1)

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

# Color mapping for emotions (BGR format)
EMOTION_COLORS = {
    'Happiness': (0, 255, 0),      # Green
    'Sadness': (255, 0, 0),        # Blue
    'Neutral': (150, 150, 150),    # Gray
    'Anger': (0, 0, 255),          # Red
    'Surprise': (0, 255, 255),     # Yellow
    'Fear': (255, 0, 255),         # Purple
    'Disgust': (0, 128, 128),      # Teal/Olive
    'Contempt': (0, 64, 255)       # Orange
}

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
                # Predict emotion
                emotion, scores = fer.predict_emotions(face_img, logits=False)
                
                # Get prediction confidence score
                pred_idx = np.argmax(scores)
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
                cv2.rectangle(overlay, (10, 80), (260, 350), (15, 15, 15), -1) # Dark panel background
                cv2.rectangle(overlay, (10, 80), (260, 350), color, 1)        # Colored panel border
                cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
                
                # Title
                cv2.putText(frame, "EMOTION PROBABILITIES", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
                
                # Draw list of emotions with live progress bars
                y_offset = 135
                for emo_name, score_val in zip(fer.idx_to_class.values(), scores):
                    # Shorten long emotion names
                    display_name = emo_name
                    if len(display_name) > 8:
                        display_name = display_name[:7] + "."
                        
                    emo_color = EMOTION_COLORS.get(emo_name, (255, 255, 255))
                    
                    # Draw text label
                    cv2.putText(frame, display_name, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
                    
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
                pass

    # Stack the original frame on the left and the mesh/emotion frame on the right
    all_frames = cvzone.stackImages([real_frame, frame], 2, 0.80)
    cv2.imshow('Orijinal (Sol) ve Mesh + Emotion', all_frames)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()