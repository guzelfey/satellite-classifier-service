from fastapi import FastAPI, UploadFile, File
from app.model import PlanetClassifier

app = FastAPI(title="Amazon Planet Classifier")
classifier = PlanetClassifier("models/model.onnx")


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    content = await file.read()

    predictions = classifier.predict(content)

    return {
        "filename": file.filename,
        "predictions": predictions
    }
