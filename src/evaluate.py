import json
import mlflow
import pandas as pd
import seaborn as sns
import mlflow.sklearn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

EXPERIMENT_NAME = "intent_chatbot_v1"
RUN_NAME = "intent_svm_tfidf_v1"
MIN_ACCURACY = 0.85

df = pd.read_csv("../data/processed/clinc_subset_processed.csv")

df = df.dropna(axis=0)
X = df['processed']
y = df['intent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

mlflow.set_experiment(EXPERIMENT_NAME)

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string=f"tags.mlflow.runName = '{RUN_NAME}'",
    max_results=1
)

if runs.empty:
    raise RuntimeError(f"No MLflow run found with name '{RUN_NAME}'")

run_id = runs.iloc[0].run_id

model_pipeline = mlflow.sklearn.load_model(model_uri=f"runs:/{run_id}/intent_model_pipeline")


y_pred = model_pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
print(report)

labels = model_pipeline.named_steps['classifier'].classes_

cm = confusion_matrix(y_test, y_pred, labels=labels)

plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

with mlflow.start_run(run_name='evaluation', run_id=run_id):
    with open("eval_classification_report.json", "w") as f:
        json.dump(report, f, indent=2)

    mlflow.log_metric("eval_accuracy", accuracy)
    mlflow.log_artifact("eval_classification_report.json")

    plt.savefig("confusion_matrix.png")
    mlflow.log_artifact("confusion_matrix.png")
    plt.close()

if accuracy < MIN_ACCURACY:
    raise ValueError(
        f"Model rejected: accuracy {accuracy:.3f} < {MIN_ACCURACY}"
    )

print(f"Evaluation passed. Accuracy: {accuracy:.3f}")

