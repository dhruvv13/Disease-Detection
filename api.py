from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import tensorflow as tf
import numpy as np
import cv2
import io

app = FastAPI(title="Pneumonia Detection API (Final Fix)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 1. MODEL LOADING ---
model = None
try:
    model = tf.keras.models.load_model('final_pneumonia_model.h5')
    print("✅ SUCCESS: MobileNetV2 Model Loaded!")
except Exception as e:
    print(f"❌ ERROR: Model load nahi hua! {e}")

CLASSES = ["NORMAL", "PNEUMONIA", "TUBERCULOSIS"]

# --- 2. RELAXED CHOWKIDAAR (Sirf Color Check Karega) ---
def is_valid_xray(img_arr):
    # Check 1: Image Colored hai kya? (Saturation Check)
    # Ye zaroori hai taaki selfies ya cartoons filter ho jayein.
    hsv = cv2.cvtColor(img_arr, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1].mean() 
    
    if saturation > 25: # Thoda margin badha diya (20 -> 25)
        return False, "Image contains Color (X-rays should be Grayscale)."

    # Check 2: Blur Check (REMOVED ❌)
    # TB X-rays blurry hote hain, isliye ye check hata diya.
    # Ab dhundhli image bhi pass ho jayegi.
    
    return True, "Valid"

def preprocess_image(image_bytes):
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img_arr = cv2.imdecode(nparr, cv2.IMREAD_COLOR) 
        
        if img_arr is None: return None, "Corrupt Image"
        
        # --- VALIDITY CHECK CALL ---
        is_valid, message = is_valid_xray(img_arr)
        if not is_valid:
            return None, message
            
        new_img = cv2.resize(img_arr, (150, 150))
        new_img = new_img.astype('float32') / 255.0  
        input_data = np.reshape(new_img, (1, 150, 150, 3))
        
        return input_data, "OK"
    except Exception as e:
        return None, str(e)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        return {"error": "Model not loaded."}

    try:
        contents = await file.read()
        processed_img, msg = preprocess_image(contents)
        
        # Agar Color Check ne roka
        if processed_img is None:
             return {
                 "filename": file.filename,
                 "result": "INVALID / NOT AN X-RAY",
                 "confidence": "0.00%",
                 "message": msg
             }
        
        # --- PREDICTION ---
        predictions = model.predict(processed_img)
        
        class_index = np.argmax(predictions[0])
        confidence = np.max(predictions[0])
        predicted_label = CLASSES[class_index]
        
        # Check 3: Confidence Guard
        # Agar model confuse hai (screenshot vagerah par), toh Uncertain bolega
        # TB ke liye thoda threshold kam kiya (0.60) taaki purane X-ray pass ho jayein
        if confidence < 0.60:
            predicted_label = "UNCERTAIN / LOW CONFIDENCE"
            msg = "Model is not sure. Looks unlike training X-rays."
        else:
            msg = "Success"
        
        return {
            "filename": file.filename,
            "result": predicted_label,
            "confidence": f"{confidence * 100:.2f}%",
            "message": msg,
            "probabilities": {
                "NORMAL": float(predictions[0][0]),
                "PNEUMONIA": float(predictions[0][1]),
                "TUBERCULOSIS": float(predictions[0][2])
            }
        }

    except Exception as e:
        return {"error": str(e)}

@app.get("/")
def home():
    return {"message": "MobileNetV2 API Running (Relaxed Mode) 🛡️"}