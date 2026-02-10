import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os

# --- 1. SETUP (SABSE IMPORTANT STEP) ---
# Apne Dataset ka 'Parent Folder' ka path yahan daalo.
# Us folder ke andar 'NORMAL', 'PNEUMONIA', 'TUBERCULOSIS' hone chahiye.
# Windows user ho toh 'r' lagana mat bhoolna starting mein.

DATASET_PATH = r"C:\Users\dhruv\OneDrive\Desktop\Project"  
# ^^^ ISKO CHANGE KARO AGAR ALAG HAI TOH ^^^

IMG_SIZE = (150, 150)
BATCH_SIZE = 32

# Path Check
if not os.path.exists(DATASET_PATH):
    print(f"❌ ERROR: Path nahi mila: {DATASET_PATH}")
    print("Please code mein 'DATASET_PATH' sahi karo.")
    exit()
else:
    print(f"✅ Dataset Path Found: {DATASET_PATH}")

# --- 2. DATA LOADERS ---
# Ye images ko thoda ghuma-phira ke (Augmentation) load karega taaki model robust bane
train_datagen = ImageDataGenerator(
    rescale=1./255,       # Normalization (0-1 range) - MobileNet likes this
    rotation_range=20,    # Thoda rotate karega
    zoom_range=0.15,      # Thoda zoom karega
    horizontal_flip=True, # Mirror image banayega
    validation_split=0.2  # 20% data testing ke liye alag
)

print("\n📥 Loading Training Data...")
train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

print("📥 Loading Validation Data...")
validation_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

# Classes confirm karo
print(f"\n🏷️ Classes Detected: {train_generator.class_indices}")
# Expected: {'NORMAL': 0, 'PNEUMONIA': 1, 'TUBERCULOSIS': 2}

# --- 3. MODEL BUILDING (Transfer Learning) ---
print("\n🧠 Downloading MobileNetV2 (Pre-trained brain)...")

# Base Model: MobileNetV2 (Without the top/head)
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(150, 150, 3))

# FREEZE the base model (Taaki purani knowledge kharab na ho)
base_model.trainable = False

# Naya Head lagao (Humari 3 classes ke liye)
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x) # Overfitting rokne ke liye
predictions = Dense(3, activation='softmax')(x) # 3 Classes output

model = Model(inputs=base_model.input, outputs=predictions)

model.compile(optimizer=Adam(learning_rate=0.0001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# --- 4. TRAIN ---
print("\n🚀 Training Started... (Chai peene ka time hai ☕)")
epochs = 5 # 5 baar dataset dekhega (MobileNet ke liye kaafi hai)

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=epochs
)

# --- 5. SAVE ---
print("\n💾 Saving Model...")
model.save('final_pneumonia_model.h5')
print("🎉 SUCCESS! 'final_pneumonia_model.h5' save ho gaya hai.")