import os
import tensorflow as tf

def convert_h5_to_tflite(h5_model_path, tflite_model_path, quantize=True):
    print(f"Loading Keras model from {h5_model_path}...")
    custom_objects = {}
    if 'mobilenet' in h5_model_path:
        custom_objects['preprocess_input'] = tf.keras.applications.mobilenet_v2.preprocess_input
    model = tf.keras.models.load_model(h5_model_path, custom_objects=custom_objects)
    
    print("Converting model to TensorFlow Lite format...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    
    if quantize:
        print("Applying post-training dynamic range quantization to reduce model size...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
    tflite_model = converter.convert()
    
    # Save the TFLite model
    with open(tflite_model_path, 'wb') as f:
        f.write(tflite_model)
        
    h5_size = os.path.getsize(h5_model_path) / (1024 * 1024)
    tflite_size = os.path.getsize(tflite_model_path) / (1024 * 1024)
    print(f"Successfully converted model!")
    print(f"Original model size: {h5_size:.2f} MB")
    print(f"TFLite model size: {tflite_size:.2f} MB")
    print(f"TFLite model saved at: {tflite_model_path}")

if __name__ == '__main__':
    # List of models to convert
    models_to_convert = [
        ('cnn_model.h5', 'cnn_model.tflite'),
        ('mobilenet_model.h5', 'mobilenet_model.tflite'),
        ('cnn_model_fer2013.h5', 'cnn_model_fer2013.tflite'),
        ('mobilenet_model_fer2013.h5', 'mobilenet_model_fer2013.tflite')
    ]
    
    converted_any = False
    for h5_path, tflite_path in models_to_convert:
        if os.path.exists(h5_path):
            convert_h5_to_tflite(h5_path, tflite_path, quantize=True)
            print("-" * 50)
            converted_any = True
            
    if not converted_any:
        print("Error: No trained models (.h5) found. Please run training scripts first (e.g. train_cnn.py or train_cnn_fer2013.py).")
