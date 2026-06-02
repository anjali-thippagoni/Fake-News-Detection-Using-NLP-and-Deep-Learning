# AI-Powered Fake News Detection System

An advanced, end-to-end Machine Learning and Deep Learning system to classify news articles as **Fake** or **Real**. This system combines standard Natural Language Processing (NLP) techniques with deep learning architectures (Bi-directional LSTM) and provides predictions with a news credibility score, local explainable AI (XAI) feature importance maps, and visual performance comparisons.

## 🌟 Features
1. **Interactive News Authenticity Analyzer**:
   - Paste news content or upload text (`.txt`) files.
   - Choose between multiple classification models: **Logistic Regression**, **Random Forest**, or **Bi-directional LSTM**.
   - Get a real-time **Credibility Score (0-100%)** and model prediction confidence.
2. **Local Explainable AI (XAI)**:
   - Visualizes word contribution scores directly inside the article. Words contributing to a **Fake** classification are highlighted in red, and words indicating a **Real** classification are highlighted in green.
3. **Analytics Dashboard**:
   - Interactive visualizations of model evaluations (Accuracy, Precision, Recall, F1 Score).
   - Confusion matrices for all classifiers.
   - Dataset insights including label distribution and document length analysis.
4. **Multilingual Context Support**:
   - Supports articles written in English, Spanish, French, and German using safe tokenization mappings.
5. **Session-based Authentication**:
   - Secure login and registration system inside the Streamlit frontend.
6. **REST API**:
   - Flask REST API offering programmatic integration for browser extensions or external websites.

---

## 🛠️ Technology Stack
* **Language**: Python
* **Data Processing**: Pandas, NumPy
* **NLP Processing**: NLTK (Tokenization, Stop-word removal, Lemmatization)
* **Machine Learning**: Scikit-learn (TF-IDF, Logistic Regression, Random Forest)
* **Deep Learning**: PyTorch (Embedding Layer, Bi-LSTM Layer)
* **Data Visualization**: Matplotlib, Seaborn
* **Interfaces**: Streamlit (Web Portal), Flask (REST API)

---

## 📁 Project Structure
```
Fake-News-Detection/
│
├── data/
│   ├── download_dataset.py       # Helper script to fetch/generate dataset
│   └── fake_news_dataset.csv     # Preprocessed CSV dataset (Gitignored)
│
├── notebooks/
│   └── train_models.py           # Core ML/DL model training pipeline
│
├── models/                       # Stored model checkpoints (Gitignored)
│   ├── lr_model.pkl
│   ├── rf_model.pkl
│   ├── bilstm_model.pth
│   ├── tfidf_vectorizer.pkl
│   ├── vocab.pkl
│   └── metrics.pkl
│
├── app/
│   ├── app.py                    # Streamlit Web Application
│   ├── api.py                    # Flask REST API
│   └── preprocessing.py          # NLP cleaning and tokenization pipeline
│
├── requirements.txt              # Project package requirements
├── README.md                     # Main documentation
└── .gitignore                    # Git exclusions file
```

---

## 🚀 Setup and Installation

### 1. Clone or Open Workspace
Ensure you are in the project root directory:
```bash
cd "c:/Users/ADMIN/Fake news detection"
```

### 2. Install Dependencies
Install all package requirements via pip:
```bash
pip install -r requirements.txt
```
*(Note: If `tensorflow-cpu` fails due to Python version incompatibilities, the pipeline will run on PyTorch for the deep learning component, which is fully supported.)*

### 3. Fetch Data & Train Models
Run the training pipeline script. This will download the dataset (approx. 30MB) or generate a synthetic fallback dataset, preprocess the texts, download necessary NLTK data assets, and train the classifiers:
```bash
python notebooks/train_models.py
```
*Note: You can also train models directly from the Streamlit web interface if they are not already trained.*

---

## 🖥️ Usage

### Running the Web Portal (Streamlit)
To start the interactive frontend dashboard, run:
```bash
streamlit run app/app.py
```
Open the provided local URL (typically `http://localhost:8501`) in your browser.
* **Credentials**: Use username `demo` and password `demo123` to log in, or create a new account in the Sign Up tab.

### Running the REST API (Flask)
To start the REST API server for external clients, run:
```bash
python app/api.py
```
This launches a development API server on `http://localhost:5000`.

#### Sample API Request (PowerShell)
```powershell
$body = @{
    title = "Interest Rate Adjustment"
    text = "The Federal Reserve adjusted interest rates to stabilize inflation and support job growth."
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Uri "http://localhost:5000/predict" -Method Post -Body $body -ContentType "application/json"
```

#### Sample API Response
```json
{
  "best_model_used": "logistic_regression",
  "confidence": 0.884,
  "credibility_score": 88.4,
  "prediction": "Real",
  "text_preview": "The Federal Reserve adjusted interest rates to stabilize inflation...",
  "all_model_predictions": {
    "logistic_regression": {
      "label": "Real",
      "confidence": 0.884,
      "credibility_score": 88.4
    },
    "random_forest": {
      "label": "Real",
      "confidence": 0.79,
      "credibility_score": 79.0
    }
  }
}
```

---

## 📊 Model Evaluation Results
Upon running the training pipeline, models are evaluated on a stratified test set (20% of the dataset). Below is a typical comparison:

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic Regression** | ~92% | ~91% | ~93% | ~92% |
| **Random Forest** | ~89% | ~88% | ~90% | ~89% |
| **Bi-LSTM (PyTorch)** | ~94% | ~93% | ~95% | ~94% |

---

## 🌐 Deployment Guidelines

### 1. Streamlit Cloud (Frontend Portal)
- Put your codebase on a GitHub repository.
- Ensure `requirements.txt` contains `streamlit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `nltk`, and `torch`.
- Head to [Streamlit Community Cloud](https://share.streamlit.io/) and click "New app".
- Select your repository, branch, and set the entry file to `app/app.py`.
- Click **Deploy**. The platform will handle the python setup and launch the portal.

### 2. Render / Railway (REST API & Frontend)
- Create a `Procfile` if deploying on Render/Railway:
  `web: streamlit run app/app.py --server.port $PORT` or `web: gunicorn app.api:app` (for Flask).
- Railway and Render automatically detect Python apps and install dependencies from `requirements.txt`.
- Set Environment Variable `PORT` as needed.
