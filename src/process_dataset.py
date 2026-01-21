import json
import pandas as pd
from config import INTENTS
from preprocess import preprocess_dataframe

def load_intent_dataset(json_path, intents):
    with open(json_path, 'r') as f:
        data = json.load(f)

    rows = []

    for split in ['train', 'test', 'val']:
        for text, intent in data[split]:
            if intent in intents:
                rows.append({
                    "text": text,
                    "intent": intent
                })

    return pd.DataFrame(rows)

def save_processed_data(df, output_path):
    df.to_csv(output_path, index=False)

df = load_intent_dataset("../data/raw/data_full.json", INTENTS)
save_processed_data(df, "../data/processed/clinc_subset.csv")

df = preprocess_dataframe(df)
df.to_csv("../data/processed/clinc_subset_processed.csv", index=False)
