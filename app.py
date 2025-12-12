import os
import uvicorn
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
import numpy as np
from io import BytesIO
from PIL import Image
import tensorflow as tf
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# Allow requests from all origins (for local testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost", "http://127.0.0.1"]
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------
# TensorFlow settings
# ---------------------------------------
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

MODEL_PATH = "model.h5"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

LABELS = [
    "IT's a ZERO", "IT's a ONE", "IT's a TWO", "IT's a THREE",
    "IT's a FOUR", "IT's a FIVE", "IT's a SIX", "IT's a SEVEN",
    "IT's a EIGHT", "IT's a NINE"
]

app = FastAPI(
    title="Digit Classification API",
    description="Upload a handwritten digit image and get prediction.",
    version="1.0"
)

@app.get("/")
def serve_home():
    return FileResponse("index.html")

@app.post("/predict")
async def predict_digit(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    try:
        image_bytes = await file.read()
        image = Image.open(BytesIO(image_bytes)).convert("L")
    except:
        raise HTTPException(status_code=400, detail="Could not process image.")

    image = image.resize((28, 28))
    img_arr = np.array(image).astype("float32") / 255.0
    img_arr = np.expand_dims(img_arr, axis=0)

    pred = model.predict(img_arr, verbose=0)
    class_id = int(np.argmax(pred[0]))
    confidence = float(np.max(pred[0]))

    return {
        "prediction": LABELS[class_id],
        "confidence": confidence
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=5000)
