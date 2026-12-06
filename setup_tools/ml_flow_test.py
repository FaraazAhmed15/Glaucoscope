import mlflow

mlflow.set_experiment("glaucoma_detection")

with mlflow.start_run():
    mlflow.log_param("model", "baseline")
    mlflow.log_metric("accuracy", 0.90)

print("Run logged")
