import re
import spacy
import mlflow
import mlflow.sklearn

nlp = spacy.load("en_core_web_sm", disable=['ner'])

PIPELINE_NAME = "intent_model_pipeline"

model_pipeline = mlflow.sklearn.load_model(
    model_uri = f"models:/{PIPELINE_NAME}/Production"
)

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text

def preprocess_text(text):
    docs = nlp(clean_text(text))
    tokens = [
        token.lemma_
        for token in docs
        if not token.is_stop and not token.is_punct
    ]
    return " ".join(tokens)

def predict_intent(text: str):
    if not text or not text.strip():
        return {
            "intent": "fallback"
        }

    preprocessed_text = preprocess_text(text)
    prediction = model_pipeline.predict([preprocessed_text])[0]

    return {
        "intent": prediction
    }

SUPPORTED_INTENTS = set(model_pipeline.named_steps['classifier'].classes_)

def route_intent(text: str):
    result = predict_intent(text)

    if result['intent'] not in SUPPORTED_INTENTS:
        return 'fallback'

    return result['intent']

print(route_intent("Hi, How are you today?"))
