print("[DEBUG] Image Checker started...")
import os
# Set thread limits to prevent NumPy/OpenBLAS deadlock hangs on macOS
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

print("[DEBUG] Importing tensorflow...")
import tensorflow as tf
print("[DEBUG] TensorFlow imported successfully!")

dataset_dir = 'dataset'
corrupt_count = 0

print("Scanning dataset using Keras image loader...")
for root, dirs, files in os.walk(dataset_dir):
    for file in files:
        # Skip hidden/system files
        if file.startswith('.') or file.lower() in ['thumbs.db', 'desktop.ini']:
            continue
        file_path = os.path.join(root, file)
        try:
            # Use the exact same loader Keras uses for training
            img = tf.keras.utils.load_img(file_path)
        except Exception as e:
            print(f"\n[CORRUPT] Failed to load image: {file_path} - Error: {e}")
            try:
                os.remove(file_path)
                print(f"[CLEANUP] Deleted corrupt file: {file_path}")
            except Exception as del_err:
                print(f"[CLEANUP] Failed to delete: {del_err}")
            corrupt_count += 1

print("-" * 50)
print(f"Scan complete. Total corrupted files deleted: {corrupt_count}")
