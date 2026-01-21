import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENT_NAME = "intent_chatbot_v1"
RUN_NAME = "intent_svm_tfidf_v1"
model_pipeline = "intent_model_pipeline"

mlflow.set_experiment(EXPERIMENT_NAME)

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
    max_results=1
)

if runs.empty:
    raise RuntimeError(f"No run found with name '{RUN_NAME}'")

run_id = runs.iloc[0].run_id

model_uri = f"runs:/{run_id}/intent_model_pipeline"

client = MlflowClient()

result = mlflow.register_model(
    model_uri=model_uri,
    name=model_pipeline
)

print(f"Registered model version: {result.version}")

client.transition_model_version_stage(
    name=model_pipeline,
    version=result.version,
    stage='Staging',
    archive_existing_versions=True
)

print("Model promoted to Staging")

client.transition_model_version_stage(
    name=model_pipeline,
    version=result.version,
    stage='Production',
    archive_existing_versions=True
)

print("Model promoted to Production")