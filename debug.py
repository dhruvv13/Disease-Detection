import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Flatten, BatchNormalization, Dense
import numpy as np
import cv2
import joblib
import os

print("\n--- DEBUGGING STARTED (Keras 3 Compatible) ---")

# 1. Image Load (Corrected Filename)
img_name = "test_image.jpeg"  # <-- Yahan .jpeg kar diya hai
if not os.path.exists(img_name):
    # Fallback agar user ne extension badal diya ho
    if os.path.exists("test_image.jpg"):
        img_name = "test_image.jpg"
    else:
        print(f"⚠️ ERROR: '{img_name}' nahi mili! Folder check karo.")
        # Dummy creation to prevent crash
        img_arr = np.random.randint(0, 255, (150, 150), dtype=np.uint8)

if os.path.exists(img_name):
    print(f"📸 Image Found: {img_name}")
    img_arr = cv2.imread(img_name, cv2.IMREAD_GRAYSCALE)
    if img_arr is None:
        print("❌ Error: Image read nahi ho payi. Format check karo.")
        img_arr = np.zeros((150, 150), dtype=np.uint8)
    else:
        img_arr = cv2.resize(img_arr, (150, 150))
else:
    img_arr = np.zeros((150, 150), dtype=np.uint8)

print(f"📊 Image Stats - Min: {img_arr.min()}, Max: {img_arr.max()}")

# DATA PREPARATION (Try both: Normal and /255)
input_data_raw = np.reshape(img_arr, (1, 150, 150, 1))           # 0-255
input_data_norm = np.reshape(img_arr / 255.0, (1, 150, 150, 1))  # 0-1

# 2. Build Model
print("\n🏗️ Building Model...")
try:
    cnn_model = Sequential()
    cnn_model.add(Conv2D(16, (3, 3), activation='relu', input_shape=(150, 150, 1)))
    cnn_model.add(MaxPool2D((2, 2)))
    cnn_model.add(Conv2D(32, (3, 3), activation='relu'))
    cnn_model.add(MaxPool2D((2, 2)))
    cnn_model.add(Conv2D(64, (3, 3), activation='relu'))
    cnn_model.add(MaxPool2D((2, 2)))
    
    # NAME THIS LAYER TO FIND IT EASILY
    cnn_model.add(Flatten(name="target_flatten")) 
    
    cnn_model.add(Dense(16, activation='relu'))
    cnn_model.add(BatchNormalization(axis=1))
    cnn_model.add(Dense(1, activation='sigmoid'))

    # Force Build
    cnn_model.predict(np.zeros((1, 150, 150, 1)), verbose=0)
    print("✅ Model Built Successfully.")
except Exception as e:
    print(f"❌ Model Build Failed: {e}")

# 3. Print Structure (Isse asli Layer Index dikhega)
print("\n🔍 MODEL SUMMARY:")
cnn_model.summary()

# 4. Load Weights
print("\n⚖️ Loading Weights...")
if os.path.exists('TESTCNN.hdf5'):
    try:
        cnn_model.load_weights('TESTCNN.hdf5')
        print("✅ Weights Loaded.")
    except Exception as e:
        print(f"❌ Weights Load Failed: {e}")
else:
    print("❌ TESTCNN.hdf5 missing!")

# 5. Extract Features & Predict
try:
    # Hum naam se layer dhoondenge (sabse safe tareeka)
    layer_output = cnn_model.get_layer("target_flatten").output
    feature_extractor = keras.Model(inputs=cnn_model.input, outputs=layer_output)
    print("✅ Feature Extractor Ready.")
    
    if os.path.exists('multiclass_rf_model.joblib'):
        rf_model = joblib.load('multiclass_rf_model.joblib')
        print("✅ Random Forest Loaded.")
        
        LABELS = {0: "NORMAL", 1: "PNEUMONIA", 2: "TUBERCULOSIS"}

        # --- TEST 1: WITHOUT Normalization (0-255) ---
        print("\n🧪 TEST 1: Raw Image (0-255)")
        feats_raw = feature_extractor.predict(input_data_raw, verbose=0)
        pred_raw = rf_model.predict(feats_raw)[0]
        prob_raw = rf_model.predict_proba(feats_raw)[0]
        print(f"   Feature Min/Max: {feats_raw.min():.2f} / {feats_raw.max():.2f}")
        print(f"   👉 Prediction: {LABELS.get(pred_raw)} (Conf: {prob_raw.max()*100:.1f}%)")

        # --- TEST 2: WITH Normalization (0-1) ---
        print("\n🧪 TEST 2: Normalized Image (0-1)")
        feats_norm = feature_extractor.predict(input_data_norm, verbose=0)
        pred_norm = rf_model.predict(feats_norm)[0]
        prob_norm = rf_model.predict_proba(feats_norm)[0]
        print(f"   Feature Min/Max: {feats_norm.min():.2f} / {feats_norm.max():.2f}")
        print(f"   👉 Prediction: {LABELS.get(pred_norm)} (Conf: {prob_norm.max()*100:.1f}%)")

    else:
        print("❌ RF Model missing!")

except Exception as e:
    print(f"❌ Prediction Error: {e}")

print("\n--- DEBUGGING END ---")