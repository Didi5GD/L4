from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.pyfunc
import pandas as pd
from typing import List

app = FastAPI()
MODEL_PATH = "exported_model"  # Исправленный путь
model = mlflow.pyfunc.load_model(MODEL_PATH)

class PredictionRequest(BaseModel):
    instances: List[List[float]]

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

@app.post("/predict")
def predict(request: PredictionRequest):
    for inst in request.instances:
        if len(inst) != 4:
            raise HTTPException(status_code=400, detail="Each instance must have exactly 4 features.")
    
    df = pd.DataFrame(
        request.instances, 
        columns=["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    )
    preds = model.predict(df).tolist()
    return {"predictions": preds, "model_version": "champion"}