import mlflow
import os

mlflow.set_tracking_uri("http://127.0.0.1:5000")
model_uri = "models:/iris-classifier@champion"

os.makedirs("exported_model", exist_ok=True)

print(f"Downloading {model_uri}...")
mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path="exported_model")
print("Model exported to ./exported_model")