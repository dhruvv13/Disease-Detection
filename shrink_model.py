import tensorflow as tf
import os

print("🔄 Shrinking model size...")

try:
    # 1. Purana model load karo
    model = tf.keras.models.load_model('final_pneumonia_model.h5')
    
    # 2. Wapas save karo bina 'Optimizer' ke (Isse size aadha ho jayega)
    model.save('final_pneumonia_model.h5', include_optimizer=False)
    
    size = os.path.getsize('final_pneumonia_model.h5') / (1024 * 1024)
    print(f"✅ Magic Done! File size ab sirf {size:.2f} MB hai.")
    print("🚀 Ab drag-and-drop try karo, ho jayega!")

except Exception as e:
    print(f"❌ Error: {e}")