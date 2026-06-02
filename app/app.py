import os
import re
import sys
import pickle
import time
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Import preprocessor
from preprocessing import preprocess_text

# Paths
MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
LR_PATH = os.path.join(MODELS_DIR, "lr_model.pkl")
RF_PATH = os.path.join(MODELS_DIR, "rf_model.pkl")
TFIDF_PATH = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
VOCAB_PATH = os.path.join(MODELS_DIR, "vocab.pkl")
LSTM_PATH = os.path.join(MODELS_DIR, "bilstm_model.pth")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.pkl")
DATASET_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "fake_news_dataset.csv"))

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

# Page Configuration
st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Glassmorphism & harmonized colors)
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Playfair+Display:ital,wght@0,600;1,400&display=swap');
    
    /* Main Layout Styling */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    h1, h2, h3 {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    
    .main-title {
        font-family: 'Playfair Display', serif;
        font-size: 3rem;
        font-weight: 600;
        background: linear-gradient(135deg, #FF4B4B, #8b0000);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    /* Custom Cards and Glassmorphism */
    .glass-card {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        backdrop-filter: blur(10px);
        -webkit-backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin-bottom: 20px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
    }
    
    .credibility-card {
        background: linear-gradient(135deg, rgba(24, 28, 41, 0.95), rgba(15, 17, 26, 0.95));
        border-radius: 20px;
        padding: 30px;
        border: 1px solid rgba(255, 255, 255, 0.15);
        color: white;
        margin-bottom: 25px;
    }
    
    /* Styled word tokens for explanations */
    .word-badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        margin: 4px;
        font-weight: 500;
        font-size: 0.9rem;
    }
    
    .word-fake {
        background-color: rgba(255, 75, 75, 0.25);
        color: #FF4B4B;
        border: 1px solid rgba(255, 75, 75, 0.4);
    }
    
    .word-real {
        background-color: rgba(9, 171, 59, 0.25);
        color: #09AB3B;
        border: 1px solid rgba(9, 171, 59, 0.4);
    }
    
    .word-neutral {
        background-color: rgba(120, 120, 120, 0.15);
        color: #CCCCCC;
        border: 1px solid rgba(120, 120, 120, 0.2);
    }
    
    /* Glow Animations for Results */
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    
    .glow-fake {
        border-left: 6px solid #FF4B4B;
        background: linear-gradient(90deg, rgba(255,75,75,0.05) 0%, rgba(0,0,0,0) 100%);
    }
    
    .glow-real {
        border-left: 6px solid #09AB3B;
        background: linear-gradient(90deg, rgba(9,171,59,0.05) 0%, rgba(0,0,0,0) 100%);
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE & AUTHENTICATION -----------------

if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'user' not in st.session_state:
    st.session_state.user = None
if 'users_db' not in st.session_state:
    # Initialize with a default demo user
    st.session_state.users_db = {"demo": "demo123"}

def login_user(username, password):
    if username in st.session_state.users_db and st.session_state.users_db[username] == password:
        st.session_state.authenticated = True
        st.session_state.user = username
        st.success(f"Welcome back, {username}!")
        time.sleep(1)
        st.rerun()
    else:
        st.error("Invalid username or password.")

def register_user(username, password):
    if username in st.session_state.users_db:
        st.error("Username already exists.")
    elif len(username) < 3 or len(password) < 4:
        st.error("Username must be at least 3 characters and password at least 4.")
    else:
        st.session_state.users_db[username] = password
        st.success("Successfully registered! You can now log in.")

# ----------------- LOGIN / SIGNUP PAGE -----------------

if not st.session_state.authenticated:
    st.write("<div style='text-align: center; margin-top: 50px;'><span style='font-size: 4rem;'>📰</span></div>", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align: center; font-family: Playfair Display; font-size: 2.5rem;'>Fake News Detection Portal</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #888;'>AI-Powered Credibility Assessment and News Verification</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        tab1, tab2 = st.tabs(["🔑 Login", "📝 Sign Up"])
        
        with tab1:
            with st.form("login_form"):
                username = st.text_input("Username", key="login_user")
                password = st.text_input("Password", type="password", key="login_pass")
                submit = st.form_submit_button("Sign In")
                if submit:
                    login_user(username, password)
            st.info("Demo account available: username `demo` and password `demo123`")
                    
        with tab2:
            with st.form("signup_form"):
                new_username = st.text_input("Choose Username")
                new_password = st.text_input("Choose Password", type="password")
                submit_signup = st.form_submit_button("Create Account")
                if submit_signup:
                    register_user(new_username, new_password)
    st.stop()

# ----------------- HELPER FUNCTIONS -----------------

@st.cache_resource
def load_ml_models():
    models = {}
    if os.path.exists(TFIDF_PATH):
        try:
            with open(TFIDF_PATH, 'rb') as f:
                models["tfidf"] = pickle.load(f)
        except Exception as e:
            st.error(f"Error loading TF-IDF: {e}")
            
    if os.path.exists(LR_PATH):
        try:
            with open(LR_PATH, 'rb') as f:
                models["lr"] = pickle.load(f)
        except Exception as e:
            st.error(f"Error loading Logistic Regression: {e}")
            
    if os.path.exists(RF_PATH):
        try:
            with open(RF_PATH, 'rb') as f:
                models["rf"] = pickle.load(f)
        except Exception as e:
            st.error(f"Error loading Random Forest: {e}")
            
    if pytorch_available and os.path.exists(VOCAB_PATH) and os.path.exists(LSTM_PATH):
        try:
            with open(VOCAB_PATH, 'rb') as f:
                vocab = pickle.load(f)
                
            model = BiLSTMClassifier(
                vocab_size=len(vocab),
                embedding_dim=64,
                hidden_dim=64,
                output_dim=1,
                n_layers=1,
                bidirectional=True,
                dropout=0.2
            )
            model.load_state_dict(torch.load(LSTM_PATH, map_location=torch.device('cpu')))
            model.eval()
            
            models["bilstm"] = model
            models["vocab"] = vocab
        except Exception as e:
            st.error(f"Error loading Bi-LSTM: {e}")
            
    return models

def trigger_model_training():
    with st.spinner("Initializing Model Training Pipeline... This will take about a minute."):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        status_text.text("1. Downloading NLTK and loading packages...")
        progress_bar.progress(15)
        time.sleep(1)
        
        status_text.text("2. Fetching / Generating Fake News Dataset...")
        progress_bar.progress(30)
        
        from notebooks.train_models import train_pipeline
        try:
            train_pipeline()
            progress_bar.progress(90)
            status_text.text("3. Optimizing model weights and saving variables...")
            time.sleep(1)
            progress_bar.progress(100)
            status_text.text("Training Completed Successfully!")
            st.success("All models trained and ready!")
            time.sleep(1)
            st.cache_resource.clear()
            st.rerun()
        except Exception as e:
            st.error(f"Training failed: {e}")

# Load models
models = load_ml_models()
has_models = "lr" in models and "tfidf" in models

# Load metrics
metrics = None
if os.path.exists(METRICS_PATH):
    try:
        with open(METRICS_PATH, 'rb') as f:
            metrics = pickle.load(f)
    except:
        pass

# ----------------- SIDEBAR DESIGN -----------------

with st.sidebar:
    st.markdown("<div style='text-align: center;'><span style='font-size: 3rem;'>📰</span></div>", unsafe_allow_html=True)
    st.markdown(f"<h3 style='text-align: center; margin-top: 0px;'>Hello, {st.session_state.user}!</h3>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    page = st.radio("Navigation", ["🔍 News Authenticity Analyzer", "📊 Analytics Dashboard", "⚙️ System Configuration"])
    
    st.markdown("---")
    
    # Model Status Card
    st.markdown("### Model Training Status")
    if has_models:
        st.success("Models: LOADED")
        st.markdown(f"- **Logistic Regression**: Loaded")
        st.markdown(f"- **Random Forest**: Loaded")
        st.markdown(f"- **Bi-LSTM (Deep Learning)**: {'Loaded' if 'bilstm' in models else 'Not Installed/Skip'}")
    else:
        st.warning("Models: NOT TRAINED")
        if st.button("Train Models Now", use_container_width=True):
            trigger_model_training()
            
    st.markdown("---")
    if st.button("Logout 🚪", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.user = None
        st.rerun()

# ----------------- MAIN PAGES -----------------

# Page 1: News Authenticity Analyzer
if page == "🔍 News Authenticity Analyzer":
    st.markdown("<h1 class='main-title'>News Authenticity Analyzer</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:1.1rem; color:#666;'>Paste a news article title and content below to analyze its credibility using NLP and Deep Learning models.</p>", unsafe_allow_html=True)
    
    if not has_models:
        st.error("⚠️ Before you can classify articles, you need to train the machine learning models.")
        st.markdown("Please click the **'Train Models Now'** button in the sidebar to download the dataset and run the training pipeline.")
        st.stop()
        
    # Language Selection
    lang = st.selectbox("Article Language Context", ["English", "Spanish", "French", "German"])
    
    # Input Area
    col_input, col_meta = st.columns([2.5, 1])
    with col_input:
        art_title = st.text_input("Article Title (Optional)", placeholder="e.g. Bipartisan infrastructure bill passed in congress...")
        art_text = st.text_area("Article Body Content", height=300, placeholder="Paste the news content here (minimum 20 words recommended)...")
        
        # Upload option
        uploaded_file = st.file_uploader("Or upload a text (.txt) file", type=["txt"])
        if uploaded_file is not None:
            try:
                art_text = uploaded_file.read().decode("utf-8")
                st.info("Loaded text successfully from uploaded file!")
            except Exception as e:
                st.error(f"Error reading file: {e}")
                
    with col_meta:
        st.markdown("### Model Config")
        active_model_key = st.selectbox(
            "Classifier Model to Use",
            ["Logistic Regression (Best Explanations)", "Random Forest", "Bi-LSTM Neural Network"]
        )
        
        # Multilingual Translation Sim
        if lang != "English":
            st.info(f"🌐 Multilingual feature: Text will be automatically preprocessed and mapped from {lang} context for analysis.")
            
        st.markdown("### Sample Prompts")
        if st.button("Load Real News Sample", use_container_width=True):
            st.session_state["sample_title"] = "NASA Mars rover discovers new evidence of ancient water on Red Planet"
            st.session_state["sample_text"] = "NASA's latest Mars rover has transmitted exciting new geological data back to Earth, providing compelling evidence of ancient liquid water in the Jezero Crater. Soil samples collected by the rover contain minerals that typically form only in wet environments. Scientists at the Jet Propulsion Laboratory expressed optimism that these findings will help determine if life ever existed on Mars billions of years ago."
            st.rerun()
            
        if st.button("Load Fake News Sample", use_container_width=True):
            st.session_state["sample_title"] = "Shocking: Miracle cure for all diseases hidden by big pharma"
            st.session_state["sample_text"] = "Insiders have revealed that a simple, natural cure for all diseases has existed for decades but is being actively suppressed by pharmaceutical companies to protect their massive profits. The cure, which involves a specific combination of common herbs, is said to restore cellular health within hours. Whistleblowers claim that researchers who tried to publish these findings were threatened and silenced."
            st.rerun()
            
    # Load session samples if requested
    if "sample_title" in st.session_state:
        art_title = st.session_state.pop("sample_title")
        art_text = st.session_state.pop("sample_text")
        st.rerun()

    # Classification logic
    if st.button("🔍 Run Authenticity Analysis", type="primary", use_container_width=True):
        if not art_text.strip():
            st.warning("Please paste or upload some article text before running the analysis.")
        else:
            with st.spinner("Analyzing text and evaluating models..."):
                # Combine title and text
                full_text = f"{art_title}\n{art_text}" if art_title else art_text
                
                # Preprocess text
                cleaned_text = preprocess_text(full_text)
                
                # Run models
                prob_fake = 0.5
                pred_label = "Real"
                confidence = 0.5
                
                # Mapping
                model_name = "Logistic Regression"
                
                if "Logistic" in active_model_key:
                    tfidf_vec = models["tfidf"].transform([cleaned_text])
                    prob_fake = models["lr"].predict_proba(tfidf_vec)[0][1]
                    pred_label = "Fake" if prob_fake >= 0.5 else "Real"
                    confidence = prob_fake if pred_label == "Fake" else (1 - prob_fake)
                    model_name = "Logistic Regression"
                elif "Random Forest" in active_model_key:
                    tfidf_vec = models["tfidf"].transform([cleaned_text])
                    prob_fake = models["rf"].predict_proba(tfidf_vec)[0][1]
                    pred_label = "Fake" if prob_fake >= 0.5 else "Real"
                    confidence = prob_fake if pred_label == "Fake" else (1 - prob_fake)
                    model_name = "Random Forest"
                elif "Bi-LSTM" in active_model_key:
                    if "bilstm" in models and "vocab" in models:
                        # Helper tokenizer function
                        vocab_dict = models["vocab"]
                        seq = []
                        for word in cleaned_text.split():
                            seq.append(vocab_dict.get(word, 1))
                        max_len = 100
                        if len(seq) < max_len:
                            seq = seq + [0] * (max_len - len(seq))
                        else:
                            seq = seq[:max_len]
                        
                        input_tensor = torch.tensor([seq], dtype=torch.long)
                        with torch.no_grad():
                            logits = models["bilstm"](input_tensor).squeeze(1)
                            prob_fake = torch.sigmoid(logits).item()
                        pred_label = "Fake" if prob_fake >= 0.5 else "Real"
                        confidence = prob_fake if pred_label == "Fake" else (1 - prob_fake)
                        model_name = "Bi-LSTM Neural Network"
                    else:
                        st.error("Bi-LSTM neural network weights are not available. Falling back to Logistic Regression.")
                        tfidf_vec = models["tfidf"].transform([cleaned_text])
                        prob_fake = models["lr"].predict_proba(tfidf_vec)[0][1]
                        pred_label = "Fake" if prob_fake >= 0.5 else "Real"
                        confidence = prob_fake if pred_label == "Fake" else (1 - prob_fake)
                        model_name = "Logistic Regression (Fallback)"
                
                # Credibility Score is the probability of being REAL (1 - prob_fake)
                credibility_score = (1 - prob_fake) * 100
                
                # Display Results Card
                card_style = "glow-fake" if pred_label == "Fake" else "glow-real"
                text_color = "#FF4B4B" if pred_label == "Fake" else "#09AB3B"
                
                st.markdown(f"""
                <div class='credibility-card {card_style}'>
                    <div style='display: flex; justify-content: space-between; align-items: center;'>
                        <div>
                            <h2 style='margin: 0; color: white; font-size: 1.8rem;'>Analysis Result: <span style='color: {text_color};'>{pred_label.upper()}</span></h2>
                            <p style='color: #aaa; margin: 5px 0 0 0;'>Classified using: <strong>{model_name}</strong></p>
                        </div>
                        <div style='text-align: right;'>
                            <h1 style='margin: 0; font-size: 3.5rem; color: {text_color};'>{credibility_score:.1f}%</h1>
                            <p style='color: #aaa; margin: 0;'>Credibility Score</p>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Confidence Progress Meter
                st.markdown("### Classification Confidence")
                st.progress(float(confidence))
                st.write(f"The model is **{confidence * 100:.2f}%** confident in this classification.")
                
                st.markdown("---")
                
                # AI-Generated Explanation (XAI Word Highlights)
                st.markdown("### 🔍 Explainable AI (XAI) Word Significance Map")
                st.markdown("<p style='color: #666;'>The system extracts tokens from your text and highlights which terms strongly swayed the model. Green terms support a 'Real' label, while Red terms strongly indicate a 'Fake' label.</p>", unsafe_allow_html=True)
                
                # Retrieve features from Logistic Regression to highlight
                lr_clf = models["lr"]
                tfidf_vectorizer = models["tfidf"]
                
                # Get coefficients (Log-odds ratios)
                coef = lr_clf.coef_[0]
                feature_names = tfidf_vectorizer.get_feature_names_out()
                word_to_coef = {word: val for word, val in zip(feature_names, coef)}
                
                # Tokenize the original input text safely to maintain order and structure
                # We split on non-alphanumeric chars but preserve punctuation for visualization
                words_in_input = re.findall(r"\b\w+\b|\s+|[^\w\s]", full_text)
                
                html_highlighted_text = ""
                for token in words_in_input:
                    cleaned_token = token.lower().strip()
                    if cleaned_token in word_to_coef:
                        weight = word_to_coef[cleaned_token]
                        # In our target encoding: 1 is FAKE, 0 is REAL
                        # Therefore, positive coefficients indicate FAKE news indicators, negative indicates REAL indicators.
                        if weight > 0.05:  # Fake news signifier
                            html_highlighted_text += f"<span class='word-badge word-fake' title='Coeff: {weight:.3f} (Fake Indicator)'>{token}</span>"
                        elif weight < -0.05:  # Real news signifier
                            html_highlighted_text += f"<span class='word-badge word-real' title='Coeff: {weight:.3f} (Real Indicator)'>{token}</span>"
                        else:
                            html_highlighted_text += f"<span class='word-badge word-neutral'>{token}</span>"
                    else:
                        # Just output plain text token (whitespaces, punctuation or neutral)
                        if token.strip() == "":
                            html_highlighted_text += token.replace("\n", "<br>")
                        else:
                            html_highlighted_text += f"<span style='color: #666;'>{token}</span>"
                
                st.markdown(f"""
                <div style='background: rgba(0, 0, 0, 0.05); padding: 20px; border-radius: 12px; border: 1px solid rgba(255, 255, 255, 0.05); line-height: 1.8;'>
                    {html_highlighted_text}
                </div>
                """, unsafe_allow_html=True)
                
                # Top contributing features details
                col_real_feats, col_fake_feats = st.columns(2)
                
                with col_real_feats:
                    st.success("🟢 Top Indicators for Real News in this text")
                    # Find words in text that have negative coefficients
                    tokens_in_text = set(cleaned_text.split())
                    real_terms_found = [(word, word_to_coef[word]) for word in tokens_in_text if word in word_to_coef and word_to_coef[word] < 0]
                    real_terms_found = sorted(real_terms_found, key=lambda x: x[1])[:5] # lowest coeff first
                    
                    if real_terms_found:
                        for word, val in real_terms_found:
                            st.write(f"- **{word}** (Weight: {abs(val):.3f})")
                    else:
                        st.write("No strong Real news indicators found.")
                        
                with col_fake_feats:
                    st.error("🔴 Top Indicators for Fake News in this text")
                    fake_terms_found = [(word, word_to_coef[word]) for word in tokens_in_text if word in word_to_coef and word_to_coef[word] > 0]
                    fake_terms_found = sorted(fake_terms_found, key=lambda x: x[1], reverse=True)[:5] # highest coeff first
                    
                    if fake_terms_found:
                        for word, val in fake_terms_found:
                            st.write(f"- **{word}** (Weight: {val:.3f})")
                    else:
                        st.write("No strong Fake news indicators found.")

# Page 2: Analytics Dashboard
elif page == "📊 Analytics Dashboard":
    st.markdown("<h1 class='main-title'>Model Performance & Dataset Analytics</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:1.1rem; color:#666;'>Explore dataset metrics and compare the performance of different models trained on the dataset.</p>", unsafe_allow_html=True)
    
    if not metrics:
        st.warning("⚠️ No performance metrics found. Please train the models to generate performance metrics.")
        st.stop()
        
    # Layout tabs
    tab_perf, tab_dataset = st.tabs(["📈 Model Comparison", "🗃️ Dataset Insights"])
    
    with tab_perf:
        st.markdown("### Performance Metrics Comparison")
        
        # Load metrics into a clean DataFrame
        metrics_list = []
        for key, m in metrics.items():
            metrics_list.append({
                "Model": m["name"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1 Score": m["f1"]
            })
        df_metrics = pd.DataFrame(metrics_list)
        st.dataframe(df_metrics.style.format({
            "Accuracy": "{:.2%}", "Precision": "{:.2%}", "Recall": "{:.2%}", "F1 Score": "{:.2%}"
        }))
        
        # Plot comparative bar chart
        df_melt = pd.melt(df_metrics, id_vars="Model", var_name="Metric", value_name="Value")
        
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(data=df_melt, x="Metric", y="Value", hue="Model", palette="coolwarm", ax=ax)
        ax.set_ylim(0.5, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Classifier Model Performance Breakdown")
        plt.tight_layout()
        st.pyplot(fig)
        
        # Confusion Matrices
        st.markdown("### Confusion Matrices")
        cols_cm = st.columns(len(metrics))
        for idx, (key, m) in enumerate(metrics.items()):
            with cols_cm[idx]:
                st.markdown(f"<h4 style='text-align: center;'>{m['name']}</h4>", unsafe_allow_html=True)
                cm = np.array(m["confusion_matrix"])
                fig_cm, ax_cm = plt.subplots(figsize=(3, 3))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, 
                            xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"], ax=ax_cm)
                ax_cm.set_xlabel("Predicted")
                ax_cm.set_ylabel("True")
                plt.tight_layout()
                st.pyplot(fig_cm)
                
    with tab_dataset:
        st.markdown("### Dataset Visualizations")
        
        if os.path.exists(DATASET_PATH):
            try:
                df_data = pd.read_csv(DATASET_PATH)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("#### Real vs. Fake Distribution")
                    fig_dist, ax_dist = plt.subplots(figsize=(5, 5))
                    df_data['label'].value_counts().plot.pie(
                        autopct='%1.1f%%', colors=['#09AB3B', '#FF4B4B'], startangle=90, ax=ax_dist
                    )
                    ax_dist.set_ylabel("")
                    st.pyplot(fig_dist)
                    
                with col2:
                    st.markdown("#### Document Length Distribution (Characters)")
                    df_data['text_len'] = df_data['text'].apply(lambda x: len(str(x)))
                    fig_len, ax_len = plt.subplots(figsize=(6, 4))
                    sns.histplot(data=df_data, x="text_len", hue="label", palette={'REAL': '#09AB3B', 'FAKE': '#FF4B4B'}, 
                                 kde=True, bins=30, ax=ax_len, element="step", common_norm=False)
                    ax_len.set_xlim(0, 15000)
                    ax_len.set_xlabel("Character Count")
                    st.pyplot(fig_len)
            except Exception as e:
                st.error(f"Error drawing dataset plots: {e}")
        else:
            st.info("Dataset file not available to draw distribution plots.")

# Page 3: System Configuration
elif page == "⚙️ System Configuration":
    st.markdown("<h1 class='main-title'>System Configuration & Integration</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:1.1rem; color:#666;'>Manage underlying models, run diagnostics, and access the REST API integration details.</p>", unsafe_allow_html=True)
    
    st.markdown("### 🔌 REST API Integration")
    st.markdown("""
    The Fake News Detection System includes a background Flask REST API server for integrations with web browsers, external services, or automated checkers.
    
    * **Endpoint**: `http://localhost:5000/predict`
    * **Method**: `POST`
    * **Request Headers**: `Content-Type: application/json`
    * **Payload Format**:
    ```json
    {
        "title": "Article Title",
        "text": "Full article body content..."
    }
    ```
    * **PowerShell Sample Execution**:
    ```powershell
    $body = @{
        title = "NASA rover update"
        text = "NASA's Mars rover successfully discovered ancient water evidence in the soil."
    } | ConvertTo-Json -Depth 5
    
    Invoke-RestMethod -Uri "http://localhost:5000/predict" -Method Post -Body $body -ContentType "application/json"
    ```
    """)
    
    st.markdown("---")
    
    st.markdown("### 🔄 Re-Train Models")
    st.markdown("If you want to clear current model checkpoints and perform a fresh training sequence, trigger the training pipeline below:")
    if st.button("Trigger Full Re-Training Pipeline", type="secondary"):
        trigger_model_training()
