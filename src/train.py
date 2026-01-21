import mlflow
import pandas as pd
import mlflow.sklearn
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("../data/processed/clinc_subset_processed.csv")

df = df.dropna(axis=0)
X = df['processed']
y = df['intent']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=15000,
    min_df=2
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

mlflow.set_experiment("intent_chatbot_v1")

with mlflow.start_run(run_name="intent_svm_tfidf_v1"):
    mlflow.log_params({
        "vectorizer": "tfidf",
        "max_features": 15000,
        "ngram_range": "(1, 2)",
        "classifier": "linear_svm"
    })

    pipe = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", LinearSVC())
    ])

    pipe.named_steps['classifier'].fit(X_train_vec, y_train)
    
    y_pred = pipe.named_steps['classifier'].predict(X_test_vec)
    accuracy = accuracy_score(y_test, y_pred)

    mlflow.log_metric("accuracy", accuracy)
    print("Testing accuracy:", accuracy)

    mlflow.sklearn.log_model(pipe, "intent_model_pipeline")

    