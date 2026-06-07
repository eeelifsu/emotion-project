import numpy as np
import tensorflow as tf
import os

EMOTION_CLASSES = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

models = {
    'cnn': 'cnn_model.tflite',
    'mobilenet': 'mobilenet_model.tflite',
    'cnn_fer2013': 'cnn_model_fer2013.tflite',
    'mobilenet_fer2013': 'mobilenet_model_fer2013.tflite'
}

for name, path in models.items():
    if not os.path.exists(path):
        print(f"{name} model path does not exist: {path}")
        continue
        
    print(f"\n--- Diagnosing Model: {name} ({path}) ---")
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    input_shape = input_details[0]['shape']
    input_dtype = input_details[0]['dtype']
    print(f"Input Shape: {input_shape}, Dtype: {input_dtype}")
    
    # Test with 3 different dummy inputs:
    # 1. Zero image
    # 2. Medium gray image (128)
    # 3. High white image (255)
    inputs = {
        'Zero input (0)': np.zeros(input_shape, dtype=np.float32),
        'Gray input (128)': np.ones(input_shape, dtype=np.float32) * 128.0,
        'White input (255)': np.ones(input_shape, dtype=np.float32) * 255.0
    }
    
    for input_name, input_data in inputs.items():
        # Set input tensor
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        
        # Get predictions
        scores = interpreter.get_tensor(output_details[0]['index'])[0]
        pred_idx = np.argmax(scores)
        predicted_class = EMOTION_CLASSES[pred_idx]
        
        print(f"  {input_name} -> Predicted: {predicted_class} (Prob: {scores[pred_idx]:.4f})")
        # Print all class scores
        scores_str = ", ".join([f"{c}: {s:.4f}" for c, s in zip(EMOTION_CLASSES, scores)])
        print(f"    Scores: {scores_str}")
