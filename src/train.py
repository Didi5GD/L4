import argparse
import mlflow
import mlflow.sklearn
mlflow.set_tracking_uri("http://127.0.0.1:5000")
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import f1_score, accuracy_score
import pandas as pd

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=["lr", "knn"], required=True)
    parser.add_argument("--c", type=float, default=1.0, help="C for LogisticRegression")
    parser.add_argument("--n_neighbors", type=int, default=5, help="n_neighbors for KNN")
    parser.add_argument("--register", action="store_true", help="Register model")
    args = parser.parse_args()

    # 1. Данные (Iris встроен)
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    
    # Разбиение 60/20/20
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)

    # 2. Выбор модели
    if args.algorithm == "lr":
        model = LogisticRegression(C=args.c, max_iter=1000, random_state=42)
        params = {"algorithm": "lr", "C": args.c}
    else:
        model = KNeighborsClassifier(n_neighbors=args.n_neighbors)
        params = {"algorithm": "knn", "n_neighbors": args.n_neighbors}

    # 3. Pipeline со StandardScaler (требование варианта)
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    # 4. Обучение и оценка на validation
    pipeline.fit(X_train, y_train)
    y_pred_val = pipeline.predict(X_val)
    val_f1 = f1_score(y_val, y_pred_val, average="macro")
    val_acc = accuracy_score(y_val, y_pred_val)

    # 5. Логирование в MLflow
    with mlflow.start_run(run_name=f"{args.algorithm}_trial"):
        mlflow.log_params(params)
        mlflow.log_metric("val_f1_macro", val_f1)
        mlflow.log_metric("val_accuracy", val_acc)
        
        mlflow.sklearn.log_model(
            pipeline, 
            "model",
            input_example=X_train.iloc[[0]], 
            registered_model_name="iris-classifier" if args.register else None
        )
        
        print(f"RUN_ID: {mlflow.active_run().info.run_id}")
        print(f"Val Macro F1: {val_f1:.4f}")

if __name__ == "__main__":
    main()