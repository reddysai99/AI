from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import os
import numpy as np
import io
import keras
from keras.utils import load_img, img_to_array
from PIL import Image

app = FastAPI(title="Brain Tumor Detection API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "brain_tumor_model.keras")
IMG_SIZE = 150  
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


model = None

@app.on_event("startup")
async def load_model_on_startup():
    global model
    print(f"Loading model from {MODEL_PATH}...")
    try:
        model = keras.saving.load_model(MODEL_PATH)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None

@app.get("/")
def read_root():
    return {"message": "Brain Tumor Detection API is running. Model loaded: " + str(model is not None)}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded. Please train the model first.")
        
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
        if img.mode != "RGB":
            img = img.convert("RGB")
            
        img = img.resize((IMG_SIZE, IMG_SIZE))
        
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        
        predictions = model.predict(img_array, verbose=0)[0]
        predicted_idx = int(np.argmax(predictions))
        confidence = float(predictions[predicted_idx])
        
        all_probabilities = {
            name: float(prob) for name, prob in zip(CLASS_NAMES, predictions)
        }
        
        recommendations = []
        if CLASS_NAMES[predicted_idx] != "No Tumor":
            recommendations = [
                {
                    "hospital_name": "Mayo Clinic Neurology Center",
                    "doctor_name": "Dr. Sarah Chen",
                    "specialty": "Neuro-Oncology Specialist",
                    "contact": "+1 (800) 555-0199",
                    "address": "200 First St. SW, Rochester, MN 55905",
                    "email": "neuro@mayoclinic.org"
                },
                {
                    "hospital_name": "Johns Hopkins Hospital",
                    "doctor_name": "Dr. James Wilson",
                    "specialty": "Chief of Neurosurgery",
                    "contact": "+1 (800) 555-0200",
                    "address": "1800 Orleans St, Baltimore, MD 21287",
                    "email": "neurosurgery@jhmi.edu"
                },
                {
                    "hospital_name": "Cleveland Clinic",
                    "doctor_name": "Dr. Emily Rostova",
                    "specialty": "Brain Tumor Institute",
                    "contact": "+1 (800) 555-0201",
                    "address": "9500 Euclid Ave, Cleveland, OH 44195",
                    "email": "braintumor@ccf.org"
                }
            ]
        
        return JSONResponse(content={
            "predicted_class": CLASS_NAMES[predicted_idx],
            "confidence": confidence,
            "all_probabilities": all_probabilities,
            "recommendations": recommendations
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
