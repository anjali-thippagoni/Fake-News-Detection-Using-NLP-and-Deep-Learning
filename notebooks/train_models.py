import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Ensure parent directories are in sys.path to import preprocessor
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.preprocessing import preprocess_text

# Initialize PyTorch if available
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False
    print("Warning: PyTorch is not available. Deep Learning training will be skipped.")

# 1. Download NLTK data assets programmatically
def setup_nltk():
    try:
        import nltk
        print("Checking NLTK datasets...")
        nltk.download('punkt', quiet=True)
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        print("NLTK datasets setup completed.")
    except Exception as e:
        print(f"Error setting up NLTK: {e}")

# 2. PyTorch LSTM Model Class Definition
if PYTORCH_AVAILABLE:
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
            # text shape: [batch size, sent len]
            embedded = self.dropout(self.embedding(text))
            # embedded shape: [batch size, sent len, emb dim]
            
            output, (hidden, cell) = self.lstm(embedded)
            
            # Concatenate the final forward and backward hidden states
            if self.lstm.bidirectional:
                hidden_feat = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
            else:
                hidden_feat = hidden[-1,:,:]
                
            return self.fc(self.dropout(hidden_feat))

def train_pipeline():
    setup_nltk()
    
    workspace_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_path = os.path.join(workspace_dir, "data", "fake_news_dataset.csv")
    models_dir = os.path.join(workspace_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    
    # Check if dataset exists, if not, download/generate it
    if not os.path.exists(data_path):
        print("Dataset not found. Triggering downloader...")
        from data.download_dataset import download_data
        download_data()
        
    print(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Dataset loaded. Total records: {df.shape[0]}")
    
    # Drop rows with missing values in text or label
    df = df.dropna(subset=['text', 'label'])
    print(f"Cleaned dataset records: {df.shape[0]}")
    
    # Standardize label to 0 (Real) and 1 (Fake)
    # The dataset Lutz Hamel uses labels REAL and FAKE
    df['target'] = df['label'].apply(lambda x: 1 if str(x).upper().strip() == 'FAKE' else 0)
    
    # Downsample dataset to speed up training on CPU and avoid memory issues
    # A size of 3,000 samples is ideal for fast execution (around 1 minute)
    max_samples = 3000
    if len(df) > max_samples:
        print(f"Downsampling dataset to {max_samples} records for training...")
        # Stratified sampling using train_test_split to maintain class balance and avoid groupby column-dropping issues
        df, _ = train_test_split(df, train_size=max_samples, stratify=df['target'], random_state=42)
        df = df.reset_index(drop=True)
        print(f"Downsampled dataset shape: {df.shape}")
        
    print("Preprocessing texts (Lowercasing, Punctuation removal, Tokenization, Lemmatization)...")
    df['cleaned_text'] = df['text'].apply(preprocess_text)
    
    # Remove rows where cleaned text is empty
    df = df[df['cleaned_text'].str.strip() != ""]
    print(f"Cleaned texts prepared. Active rows: {df.shape[0]}")
    
    # Train-test split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df['cleaned_text'], df['target'], test_size=0.2, random_state=42, stratify=df['target']
    )
    
    print("\n--- Training Machine Learning Models (Logistic Regression & Random Forest) ---")
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(X_train_raw)
    X_test_tfidf = tfidf.transform(X_test_raw)
    
    # Save TF-IDF Vectorizer
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(tfidf, f)
    print("Saved TF-IDF Vectorizer.")
    
    # Logistic Regression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_tfidf, y_train)
    lr_preds = lr.predict(X_test_tfidf)
    
    lr_acc = accuracy_score(y_test, lr_preds)
    lr_prec, lr_rec, lr_f1, _ = precision_recall_fscore_support(y_test, lr_preds, average='binary')
    lr_cm = confusion_matrix(y_test, lr_preds).tolist()
    print(f"Logistic Regression - Accuracy: {lr_acc:.4f}, Precision: {lr_prec:.4f}, Recall: {lr_rec:.4f}, F1: {lr_f1:.4f}")
    
    # Save LR model
    lr_model_path = os.path.join(models_dir, "lr_model.pkl")
    with open(lr_model_path, 'wb') as f:
        pickle.dump(lr, f)
    print("Saved Logistic Regression Model.")
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train_tfidf, y_train)
    rf_preds = rf.predict(X_test_tfidf)
    
    rf_acc = accuracy_score(y_test, rf_preds)
    rf_prec, rf_rec, rf_f1, _ = precision_recall_fscore_support(y_test, rf_preds, average='binary')
    rf_cm = confusion_matrix(y_test, rf_preds).tolist()
    print(f"Random Forest - Accuracy: {rf_acc:.4f}, Precision: {rf_prec:.4f}, Recall: {rf_rec:.4f}, F1: {rf_f1:.4f}")
    
    # Save RF model
    rf_model_path = os.path.join(models_dir, "rf_model.pkl")
    with open(rf_model_path, 'wb') as f:
        pickle.dump(rf, f)
    print("Saved Random Forest Model.")
    
    # Deep Learning (Bi-LSTM) Model
    lstm_acc, lstm_prec, lstm_rec, lstm_f1 = 0.0, 0.0, 0.0, 0.0
    lstm_cm = [[0, 0], [0, 0]]
    
    if PYTORCH_AVAILABLE:
        print("\n--- Training Deep Learning Model (Bi-LSTM in PyTorch) ---")
        
        # Tokenizer vocabulary creation
        # Build vocabulary from words that appear in X_train_raw
        word_freq = {}
        for text in X_train_raw:
            for word in text.split():
                word_freq[word] = word_freq.get(word, 0) + 1
                
        # Keep top 10000 words
        vocab_size = 10000
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)[:vocab_size - 2]
        
        # word-to-idx mapping (0 is for padding, 1 is for unknown words)
        vocab = {word: idx + 2 for idx, (word, _) in enumerate(sorted_words)}
        vocab["<PAD>"] = 0
        vocab["<UNK>"] = 1
        
        # Save vocabulary
        vocab_path = os.path.join(models_dir, "vocab.pkl")
        with open(vocab_path, 'wb') as f:
            pickle.dump(vocab, f)
        print("Saved Vocabulary mapping.")
        
        def text_to_sequence(text, max_len=100):
            seq = []
            for word in text.split():
                seq.append(vocab.get(word, 1)) # 1 is <UNK>
            # Pad or truncate
            if len(seq) < max_len:
                seq = seq + [0] * (max_len - len(seq)) # 0 is <PAD>
            else:
                seq = seq[:max_len]
            return seq
            
        # Convert texts to sequences
        X_train_seq = np.array([text_to_sequence(text) for text in X_train_raw])
        X_test_seq = np.array([text_to_sequence(text) for text in X_test_raw])
        
        # Create DataLoader
        train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.long), torch.tensor(y_train.values, dtype=torch.float32))
        test_dataset = TensorDataset(torch.tensor(X_test_seq, dtype=torch.long), torch.tensor(y_test.values, dtype=torch.float32))
        
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
        
        # Initialize model
        embedding_dim = 64
        hidden_dim = 64
        n_layers = 1
        bidirectional = True
        dropout = 0.2
        
        model = BiLSTMClassifier(
            vocab_size=len(vocab), 
            embedding_dim=embedding_dim, 
            hidden_dim=hidden_dim, 
            output_dim=1, 
            n_layers=n_layers, 
            bidirectional=bidirectional, 
            dropout=dropout
        )
        
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.005)
        
        # Train model
        model.train()
        epochs = 8
        print(f"Training PyTorch Bi-LSTM for {epochs} epochs...")
        for epoch in range(epochs):
            total_loss = 0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                predictions = model(batch_x).squeeze(1)
                loss = criterion(predictions, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch {epoch+1}/{epochs} - Average Loss: {total_loss/len(train_loader):.4f}")
            
        # Evaluate model
        model.eval()
        all_preds = []
        all_targets = []
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                predictions = model(batch_x).squeeze(1)
                probs = torch.sigmoid(predictions)
                preds = (probs >= 0.5).int()
                all_preds.extend(preds.numpy())
                all_targets.extend(batch_y.numpy())
                
        all_preds = np.array(all_preds)
        all_targets = np.array(all_targets)
        
        lstm_acc = accuracy_score(all_targets, all_preds)
        lstm_prec, lstm_rec, lstm_f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='binary')
        lstm_cm = confusion_matrix(all_targets, all_preds).tolist()
        print(f"PyTorch Bi-LSTM - Accuracy: {lstm_acc:.4f}, Precision: {lstm_prec:.4f}, Recall: {lstm_rec:.4f}, F1: {lstm_f1:.4f}")
        
        # Save PyTorch Model
        torch.save(model.state_dict(), os.path.join(models_dir, "bilstm_model.pth"))
        print("Saved Bi-LSTM Model weights.")
        
    # Store performance metrics comparison
    metrics = {
        "lr": {
            "name": "Logistic Regression",
            "accuracy": lr_acc,
            "precision": lr_prec,
            "recall": lr_rec,
            "f1": lr_f1,
            "confusion_matrix": lr_cm
        },
        "rf": {
            "name": "Random Forest",
            "accuracy": rf_acc,
            "precision": rf_prec,
            "recall": rf_rec,
            "f1": rf_f1,
            "confusion_matrix": rf_cm
        }
    }
    
    if PYTORCH_AVAILABLE:
        metrics["bilstm"] = {
            "name": "Bi-LSTM Neural Network",
            "accuracy": lstm_acc,
            "precision": lstm_prec,
            "recall": lstm_rec,
            "f1": lstm_f1,
            "confusion_matrix": lstm_cm
        }
        
    metrics_path = os.path.join(models_dir, "metrics.pkl")
    with open(metrics_path, 'wb') as f:
        pickle.dump(metrics, f)
    print("Saved evaluation metrics comparison.")
    
    print("\n--- Training Pipeline Completed Successfully! ---")
    
if __name__ == "__main__":
    train_pipeline()
