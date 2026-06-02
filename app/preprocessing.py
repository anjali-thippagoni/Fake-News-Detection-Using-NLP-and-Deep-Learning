import re
import string

# Fallback English stop words list in case NLTK stopwords aren't available
FALLBACK_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd",
    'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers',
    'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which',
    'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if',
    'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
    'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out',
    'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why',
    'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not',
    'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should',
    "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn', "couldn't",
    'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't",
    'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
}

# Try importing NLTK modules, but build safe fallbacks
_nltk_available = False
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import WordNetLemmatizer
    _nltk_available = True
except ImportError:
    pass

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = None
        self.stop_words = FALLBACK_STOPWORDS
        
        if _nltk_available:
            try:
                # Initialize lemmatizer
                self.lemmatizer = WordNetLemmatizer()
                # Get stopwords
                self.stop_words = set(stopwords.words('english'))
            except Exception:
                # If downloading or loading failed, keep fallbacks
                pass

    def clean_text(self, text):
        """
        Full text cleaning pipeline:
        1. Lowercasing
        2. Removing HTML tags
        3. Removing URLs
        4. Removing punctuation and special characters
        5. Tokenization
        6. Stop-word removal
        7. Lemmatization
        """
        if not isinstance(text, str):
            return ""
        
        # 1. Lowercasing
        text = text.lower()
        
        # 2. Removing HTML tags
        text = re.sub(r'<[^>]+>', ' ', text)
        
        # 3. Removing URLs
        text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
        
        # 4. Removing punctuation
        # Also replace newlines and tabs with spaces
        text = re.sub(r'\s+', ' ', text)
        
        # Using string.punctuation to remove punctuation characters
        translator = str.maketrans('', '', string.punctuation)
        text = text.translate(translator)
        
        # 5. Tokenization
        tokens = []
        if _nltk_available:
            try:
                tokens = word_tokenize(text)
            except Exception:
                tokens = text.split()
        else:
            tokens = text.split()
            
        # 6. Stop-word removal & 7. Lemmatization
        cleaned_tokens = []
        for word in tokens:
            # Strip extra whitespace and check length
            word = word.strip()
            if not word or word in self.stop_words:
                continue
                
            # Lemmatization
            if self.lemmatizer:
                try:
                    word = self.lemmatizer.lemmatize(word)
                except Exception:
                    pass  # Keep word as-is
            cleaned_tokens.append(word)
            
        return " ".join(cleaned_tokens)

# Singleton preprocessor instance
_preprocessor = None

def get_preprocessor():
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = TextPreprocessor()
    return _preprocessor

def preprocess_text(text):
    return get_preprocessor().clean_text(text)
