import os
import sys
import pickle
import numpy as np
from flask import Flask, request, jsonify

# Import preprocessor
from preprocessing import preprocess_text

app = Flask(__name__)

# Paths
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
LR_PATH = os.path.join(MODELS_DIR, "lr_model.pkl")
RF_PATH = os.path.join(MODELS_DIR, "rf_model.pkl")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
VOCAB_PATH = os.path.join(MODELS_DIR, "vocab.pkl")
LSTM_PATH = os.path.join(MODELS_DIR, "bilstm_model.pth")

# Global model references
lr_model = None
rf_model = None
tfidf_vectorizer = None
lstm_model = None
vocab = None
# Try importing torch
pytorch_available = False
torch = None
BiLSTMClassifier = None
try:
    import torch
    import torch.nn as nn
    pytorch_available = True
    
    # Bi-LSTM Classifier class (must match training script definition)
    class BiLSTMClassifier(nn.Module):
        def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, bidirectional, dropout):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
            self.lstm = nn.LSTM(embedding_dim, 
                                hidden_dim, 
                                num_layers=n_layers, 
                                bidirectional=bidirectional, 
                                dropout=dropout if n_layers > 1 else 0,
                                batch_first=True)
            self.fc = nn.Linear(hidden_dim * 2 if bidirectional else hidden_dim, output_dim)
            self.dropout = nn.Dropout(dropout)
            
        def forward(self, text):
            embedded = self.dropout(self.embedding(text))
            output, (hidden, cell) = self.lstm(embedded)
            if self.lstm.bidirectional:
                hidden_feat = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
            else:
                hidden_feat = hidden[-1,:,:]
            return self.fc(self.dropout(hidden_feat))
except ImportError:
    pass

def load_models():
    global lr_model, rf_model, tfidf_vectorizer, lstm_model, vocab
    
    # Load TF-IDF Vectorizer
    if os.path.exists(TFIDF_PATH):
        try:
            with open(TFIDF_PATH, 'rb') as f:
                tfidf_vectorizer = pickle.load(f)
            print("Successfully loaded TF-IDF Vectorizer.")
        except Exception as e:
            print(f"Error loading TF-IDF Vectorizer: {e}")
            
    # Load Logistic Regression
    if os.path.exists(LR_PATH):
        try:
            with open(LR_PATH, 'rb') as f:
                lr_model = pickle.load(f)
            print("Successfully loaded Logistic Regression model.")
        except Exception as e:
            print(f"Error loading Logistic Regression model: {e}")
            
    # Load Random Forest
    if os.path.exists(RF_PATH):
        try:
            with open(RF_PATH, 'rb') as f:
                rf_model = pickle.load(f)
            print("Successfully loaded Random Forest model.")
        except Exception as e:
            print(f"Error loading Random Forest model: {e}")

    # Load PyTorch LSTM
    if pytorch_available and os.path.exists(VOCAB_PATH) and os.path.exists(LSTM_PATH):
        try:
            with open(VOCAB_PATH, 'rb') as f:
                vocab = pickle.load(f)
            
            # Recreate model architecture
            embedding_dim = 64
            hidden_dim = 64
            n_layers = 1
            bidirectional = True
            dropout = 0.2
            
            lstm_model = BiLSTMClassifier(
                vocab_size=len(vocab),
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                output_dim=1,
                n_layers=n_layers,
                bidirectional=bidirectional,
                dropout=dropout
            )
            lstm_model.load_state_dict(torch.load(LSTM_PATH, map_location=torch.device('cpu')))
            lstm_model.eval()
            print("Successfully loaded Bi-LSTM model.")
        except Exception as e:
            print(f"Error loading Bi-LSTM model: {e}")

# Helper function to tokenize inputs for LSTM
def text_to_sequence(text, vocab_dict, max_len=100):
    seq = []
    for word in text.split():
        seq.append(vocab_dict.get(word, 1)) # 1 is <UNK>
    if len(seq) < max_len:
        seq = seq + [0] * (max_len - len(seq))
    else:
        seq = seq[:max_len]
    return seq

@app.route('/health', methods=['GET'])
def health():
    models_status = {
        "lr_loaded": lr_model is not None,
        "rf_loaded": rf_model is not None,
        "lstm_loaded": lstm_model is not None,
        "tfidf_loaded": tfidf_vectorizer is not None
    }
    return jsonify({
        "status": "healthy",
        "models": models_status,
        "pytorch_available": pytorch_available
    }), 200

@app.route('/predict', methods=['POST'])
def predict():
    # Make sure models are loaded (in case they were trained after start)
    if lr_model is None or tfidf_vectorizer is None:
        load_models()
        
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "No text field provided in the request body."}), 400
        
    title = data.get('title', '')
    text = data.get('text', '')
    
    # Combine title and text if title is provided
    full_text = f"{title}\n{text}" if title else text
    
    # Clean text
    cleaned_text = preprocess_text(full_text)
    if not cleaned_text.strip():
        return jsonify({"error": "The input text is empty after preprocessing."}), 400
        
    predictions = {}
    
    # 1. Predict with Logistic Regression (using TF-IDF)
    if lr_model is not None and tfidf_vectorizer is not None:
        try:
            vectorized = tfidf_vectorizer.transform([cleaned_text])
            prob_fake = lr_model.predict_proba(vectorized)[0][1]
            label = "Fake" if prob_fake >= 0.5 else "Real"
            confidence = prob_fake if label == "Fake" else (1 - prob_fake)
            credibility = (1 - prob_fake) * 100
            
            predictions["logistic_regression"] = {
                "label": label,
                "confidence": float(confidence),
                "credibility_score": float(credibility)
            }
        except Exception as e:
            predictions["logistic_regression"] = {"error": str(e)}
            
    # 2. Predict with Random Forest (using TF-IDF)
    if rf_model is not None and tfidf_vectorizer is not None:
        try:
            vectorized = tfidf_vectorizer.transform([cleaned_text])
            prob_fake = rf_model.predict_proba(vectorized)[0][1]
            label = "Fake" if prob_fake >= 0.5 else "Real"
            confidence = prob_fake if label == "Fake" else (1 - prob_fake)
            credibility = (1 - prob_fake) * 100
            
            predictions["random_forest"] = {
                "label": label,
                "confidence": float(confidence),
                "credibility_score": float(credibility)
            }
        except Exception as e:
            predictions["random_forest"] = {"error": str(e)}

    # 3. Predict with PyTorch Bi-LSTM
    if lstm_model is not None and vocab is not None:
        try:
            seq = text_to_sequence(cleaned_text, vocab)
            input_tensor = torch.tensor([seq], dtype=torch.long)
            with torch.no_grad():
                logits = lstm_model(input_tensor).squeeze(1)
                prob_fake = torch.sigmoid(logits).item()
                
            label = "Fake" if prob_fake >= 0.5 else "Real"
            confidence = prob_fake if label == "Fake" else (1 - prob_fake)
            credibility = (1 - prob_fake) * 100
            
            predictions["bilstm"] = {
                "label": label,
                "confidence": float(confidence),
                "credibility_score": float(credibility)
            }
        except Exception as e:
            predictions["bilstm"] = {"error": str(e)}
            
    # Find the best overall consensus/prediction (using LR as default or average)
    if not predictions:
        return jsonify({"error": "No models are loaded. Please run model training first."}), 503
        
    # We will pick the default best model (Logistic Regression if available, else first loaded)
    best_model_name = "logistic_regression"
    if best_model_name not in predictions or "error" in predictions[best_model_name]:
        loaded_keys = [k for k, v in predictions.items() if "error" not in v]
        if loaded_keys:
            best_model_name = loaded_keys[0]
        else:
            return jsonify({"error": "All loaded models encountered prediction errors."}), 500
            
    best_pred = predictions[best_model_name]
    
    response = {
        "text_preview": text[:150] + "..." if len(text) > 150 else text,
        "prediction": best_pred["label"],
        "confidence": best_pred["confidence"],
        "credibility_score": best_pred["credibility_score"],
        "all_model_predictions": predictions,
        "best_model_used": best_model_name
    }
    
    return jsonify(response), 200

if __name__ == '__main__':
    # Pre-load models on startup
    load_models()
    # Run API on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
