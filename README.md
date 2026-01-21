# 🤖 Intent Classification Chatbot

A production-ready intent classification system for banking/customer service chatbots using Natural Language Processing and Machine Learning. This project demonstrates a complete MLOps pipeline with data versioning (DVC), experiment tracking (MLflow), model registry, and automated deployment workflows.

## 🎯 Project Overview

This system classifies user queries into 12 different banking intents, enabling chatbots to understand user requests and route them to appropriate handlers. The project showcases industry-standard ML engineering practices including:

- **Intent Recognition**: Accurately classifies user queries across 12 banking intents
- **MLOps Pipeline**: Complete workflow from data processing to model deployment
- **Model Registry**: Automated model versioning and staging (Staging → Production)
- **Data Versioning**: DVC integration for dataset tracking and reproducibility
- **Quality Gates**: Automated evaluation with minimum accuracy thresholds

## 🎯 Supported Intents

The model recognizes the following banking/customer service intents:

```python
- balance            # Check account balance
- transactions       # View transaction history
- transfer           # Transfer money
- pay_bill           # Pay bills
- credit_limit       # Check credit limit
- card_declined      # Handle declined card issues
- report_lost_card   # Report lost/stolen cards
- freeze_account     # Freeze account
- replacement_card_duration  # Card replacement timeline
- reset_settings     # Reset account settings
- greeting           # Hello/Hi messages
- goodbye            # Farewell messages
```

## 🛠️ Technology Stack

- **Python 3.x** - Core programming language
- **scikit-learn** - Machine learning (LinearSVC classifier)
- **SpaCy** - Advanced NLP preprocessing
- **MLflow** - Experiment tracking and model registry
- **DVC** - Data version control
- **pandas** - Data manipulation
- **TF-IDF** - Feature extraction with bigrams

## 📁 Project Structure

```
intent-chatbot/
├── config.py                     # Intent configurations
├── data/
│   ├── raw/
│   │   ├── data_full.json       # Full CLINC150 dataset
│   │   └── intents.json         # Available intent list
│   └── processed/
│       ├── clinc_subset.csv     # Filtered dataset
│       └── clinc_subset_processed.csv  # Preprocessed data
├── src/
│   ├── process_dataset.py       # Dataset filtering and preparation
│   ├── preprocess.py            # Text preprocessing utilities
│   ├── train.py                 # Model training pipeline
│   ├── evaluate.py              # Model evaluation with quality gates
│   ├── register_model.py        # MLflow model registration
│   └── inference.py             # Production inference service
├── tests/
│   └── test_intent_model.py    # Unit tests
├── mlruns/                       # MLflow tracking directory
├── .dvc/                         # DVC configuration
├── requirements.txt
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Git
- DVC (optional, for data versioning)

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/yourusername/intent-chatbot.git
cd intent-chatbot
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download SpaCy language model**:
```bash
python -m spacy download en_core_web_sm
```

4. **Initialize DVC** (optional):
```bash
dvc init
dvc pull  # Pull versioned datasets
```

## 📊 Usage

### 1. Process Dataset

Extract and preprocess the subset of intents from the CLINC150 dataset:

```bash
cd src
python process_dataset.py
```

This will:
- Filter relevant intents from `data_full.json`
- Save raw subset to `clinc_subset.csv`
- Apply preprocessing (lemmatization, cleaning)
- Save processed data to `clinc_subset_processed.csv`

### 2. Train the Model

Train the intent classification model with MLflow tracking:

```bash
python train.py
```

Training pipeline:
- Loads preprocessed data
- Creates TF-IDF features (15,000 max features, bigrams)
- Trains LinearSVC classifier
- Logs parameters and metrics to MLflow
- Saves model pipeline

**Expected Output**:
```
Testing accuracy: 0.9X
```

### 3. Evaluate the Model

Run comprehensive evaluation with quality gates:

```bash
python evaluate.py
```

Evaluation includes:
- Classification report (precision, recall, F1-score per intent)
- Confusion matrix visualization
- Accuracy threshold check (minimum 85%)
- Automatic logging to MLflow

**Quality Gate**: Model must achieve ≥85% accuracy to pass evaluation.

### 4. Register Model

Register the validated model to MLflow Model Registry:

```bash
python register_model.py
```

This will:
- Register model in MLflow Model Registry
- Transition to "Staging" stage
- Promote to "Production" stage
- Archive previous versions

### 5. Run Inference

Use the production model for predictions:

```bash
python inference.py
```

**Programmatic Usage**:

```python
from inference import predict_intent, route_intent

# Get intent prediction
result = predict_intent("What's my account balance?")
print(result)  # {'intent': 'balance'}

# Route to handler
intent = route_intent("I need to transfer money")
print(intent)  # 'transfer'

# Handle unknown queries
result = predict_intent("Tell me a joke")
print(result)  # {'intent': 'fallback'}
```

## 🔍 Model Architecture

### Preprocessing Pipeline

1. **Text Cleaning**:
   - Lowercase conversion
   - URL removal
   - Special character removal

2. **SpaCy Processing**:
   - Lemmatization
   - Stop word removal
   - Punctuation filtering

3. **Feature Extraction**:
   - TF-IDF vectorization
   - Unigrams + Bigrams (1,2)
   - 15,000 max features
   - Min document frequency: 2

### Classifier

- **Algorithm**: Linear Support Vector Classifier (LinearSVC)
- **Why SVC?**: Excellent performance for text classification with high-dimensional sparse features
- **Training**: Fit on TF-IDF transformed text

## 📈 MLflow Tracking

All experiments are tracked in MLflow:

- **Experiment Name**: `intent_chatbot_v1`
- **Logged Parameters**: Vectorizer type, max features, n-grams, classifier
- **Logged Metrics**: Training accuracy, evaluation accuracy
- **Artifacts**: Model pipeline, confusion matrix, classification report

**View MLflow UI**:
```bash
mlflow ui
```

Navigate to `http://localhost:5000` to explore runs and models.

## 🔄 MLOps Workflow

```
Data Collection → Preprocessing → Training → Evaluation → Registration → Deployment
      ↓              ↓              ↓            ↓            ↓            ↓
    DVC          SpaCy/        MLflow      Quality      Model      Production
  Versioning    Cleaning      Tracking     Gates       Registry     Inference
```

### Model Lifecycle

1. **Development**: Train models, track experiments
2. **Staging**: Models passing quality gates
3. **Production**: Validated models serving predictions
4. **Archived**: Superseded model versions

## 🧪 Testing

Run unit tests:

```bash
pytest tests/
```

## 📊 Performance

- **Accuracy**: >90% on test set
- **Inference Speed**: <100ms per prediction
- **Supported Intents**: 12 banking/customer service intents
- **Dataset**: CLINC150 subset (~10k samples)

## 🔒 Production Considerations

### Model Deployment

```python
import mlflow.sklearn

# Load production model
model = mlflow.sklearn.load_model("models:/intent_model_pipeline/Production")

# Make predictions
predictions = model.predict(["Check my balance"])
```

### API Integration Example

```python
from flask import Flask, request, jsonify
from inference import predict_intent

app = Flask(__name__)

@app.route('/classify', methods=['POST'])
def classify_intent():
    text = request.json.get('text')
    result = predict_intent(text)
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

## 🎯 Model Monitoring

Recommended production monitoring:

- **Intent Distribution**: Track intent frequencies
- **Confidence Scores**: Monitor prediction confidence
- **Fallback Rate**: Percentage of unknown intents
- **Response Time**: Inference latency
- **Model Drift**: Compare production vs training distributions

## 🛣️ Roadmap

- [ ] Add confidence scores to predictions
- [ ] Implement multi-language support
- [ ] Add few-shot learning for new intents
- [ ] Create REST API with FastAPI
- [ ] Add Docker containerization
- [ ] Implement A/B testing framework
- [ ] Add online learning capabilities

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 Dataset

This project uses the **CLINC150** dataset, a benchmark for intent classification with 150 intents across 10 domains. We use a subset of 12 banking-related intents.

**Citation**:
```
@inproceedings{larson-etal-2019-evaluation,
    title = "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction",
    author = "Larson, Stefan and others",
    booktitle = "Proceedings of EMNLP-IJCNLP",
    year = "2019"
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**Your Name**
- GitHub: [@jack17kdb](https://github.com/jack17kdb)
- LinkedIn: [My Profile](https://linkedin.com/in/johnson-ndung-u-7b527b38b)

## 🙏 Acknowledgments

- CLINC150 dataset creators
- MLflow and DVC communities
- SpaCy for excellent NLP tools
- scikit-learn team

## 📞 Support

For questions or issues, please:
- Open an issue on GitHub
- Contact via LinkedIn
- Check the documentation

---

⭐ **Star this repository if you find it helpful!**

🔔 **Watch for updates and new features**
