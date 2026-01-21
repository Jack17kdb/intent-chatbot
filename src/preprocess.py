import re
import spacy
import pandas as pd

nlp = spacy.load("en_core_web_sm", disable=['ner'])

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

def preprocess_dataframe(df):
    df = df.copy()
    df['processed'] = df['text'].apply(preprocess_text)
    df = df.drop(['text'], axis=1)
    df = df.dropna(axis=0)
    return df