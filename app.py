from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import warnings
import time
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
except:
    print("NLTK downloads completed")

# Add cache busting
@app.context_processor
def inject_cache_bust():
    return dict(cache_bust=int(time.time()))

class FakeNewsDetector:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.is_trained = False
    
    def simple_preprocess_text(self, text):
        """Text preprocessing"""
        if isinstance(text, str):
            text = text.lower()
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            tokens = text.split()
            tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                     if word not in self.stop_words and len(word) > 2]
            return ' '.join(tokens)
        return ''
    
    def train_model(self):
        """Train the model"""
        try:
            print("Training model...")
            # Load data
            fake_news = pd.read_csv('Fake.csv')
            real_news = pd.read_csv('True.csv')
            
            fake_news['label'] = 1
            real_news['label'] = 0
            data = pd.concat([fake_news, real_news], ignore_index=True)
            data = data.sample(frac=1, random_state=42).reset_index(drop=True)
            
            # Use smaller sample for faster training
            data = data.sample(n=5000, random_state=42)
            
            # Preprocess
            print("Preprocessing text...")
            data['cleaned_text'] = data['text'].apply(self.simple_preprocess_text)
            data = data[data['cleaned_text'].str.len() > 0]
            
            X = data['cleaned_text']
            y = data['label']
            
            # Vectorize and train
            print("Vectorizing text...")
            X_vectorized = self.vectorizer.fit_transform(X)
            print("Training model...")
            self.model.fit(X_vectorized, y)
            self.is_trained = True
            
            # Save model
            joblib.dump({
                'model': self.model,
                'vectorizer': self.vectorizer
            }, 'fake_news_model.pkl')
            
            print("Model trained successfully!")
            return True
            
        except Exception as e:
            print(f"Training error: {e}")
            return False
    
    def load_model(self):
        """Load trained model"""
        try:
            print("Loading existing model...")
            model_data = joblib.load('fake_news_model.pkl')
            self.model = model_data['model']
            self.vectorizer = model_data['vectorizer']
            self.is_trained = True
            print("Model loaded successfully!")
            return True
        except Exception as e:
            print(f"Model loading failed: {e}")
            return False
    
    def predict(self, text):
        """Predict if text is fake or real"""
        if not self.is_trained:
            if not self.load_model():
                if not self.train_model():
                    return {"error": "Model not trained and could not be trained"}
        
        cleaned_text = self.simple_preprocess_text(text)
        if len(cleaned_text.split()) < 5:  # Minimum words check
            return {"error": "Text is too short. Please enter a longer news article."}
        
        text_vectorized = self.vectorizer.transform([cleaned_text])
        
        prediction = self.model.predict(text_vectorized)[0]
        probability = self.model.predict_proba(text_vectorized)[0]
        
        return {
            'prediction': 'FAKE' if prediction == 1 else 'REAL',
            'confidence': float(max(probability)),
            'fake_probability': float(probability[1]),
            'real_probability': float(probability[0])
        }

# Initialize detector
detector = FakeNewsDetector()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get text from JSON
        data = request.get_json()
        text = data.get('text', '')
        
        if not text.strip():
            return jsonify({'error': 'Please enter some text'})
        
        result = detector.predict(text)
        
        if 'error' in result:
            return jsonify(result)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'})

@app.route('/train', methods=['POST'])
def train():
    try:
        success = detector.train_model()
        if success:
            return jsonify({'message': 'Model trained successfully!'})
        else:
            return jsonify({'error': 'Training failed. Check console for details.'})
    except Exception as e:
        return jsonify({'error': str(e)})

# Add headers to prevent caching
@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '-1'
    return response

if __name__ == '__main__':
    # Try to load existing model first
    detector.load_model()
    app.run(debug=True, host='0.0.0.0', port=5000)