import joblib
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import re
import nltk

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

class NewsPredictor:
    def __init__(self, model_path='best_fake_news_model.pkl'):
        self.model_data = joblib.load(model_path)
        self.model = self.model_data['model']
        self.vectorizer = self.model_data['vectorizer']
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text):
        """Preprocess text for prediction"""
        if isinstance(text, str):
            text = text.lower()
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            tokens = word_tokenize(text)
            tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                     if word not in self.stop_words and len(word) > 2]
            return ' '.join(tokens)
        return ''
    
    def predict(self, text):
        """Predict if news is fake or real"""
        cleaned_text = self.preprocess_text(text)
        text_vectorized = self.vectorizer.transform([cleaned_text])
        
        prediction = self.model.predict(text_vectorized)[0]
        probability = self.model.predict_proba(text_vectorized)[0]
        
        return {
            'prediction': 'FAKE' if prediction == 1 else 'REAL',
            'confidence': max(probability),
            'fake_probability': probability[1],
            'real_probability': probability[0]
        }

# Example usage
if __name__ == "__main__":
    predictor = NewsPredictor()
    
    # Test with sample text
    test_text = "The government has announced free electricity for everyone starting next month."
    result = predictor.predict(test_text)
    
    print(f"Text: {test_text}")
    print(f"Prediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.2%}")