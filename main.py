import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from nltk import data
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data with error handling
try:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt_tab', quiet=True)  # Add this missing resource
    nltk.download('omw-1.4', quiet=True)
except:
    print("NLTK downloads completed")

class FakeNewsDetector:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Naive Bayes': MultinomialNB(),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
        }
        self.results = {}
    
    def load_data(self, fake_file='Fake.csv', real_file='True.csv'):
        """Load and combine fake and real news datasets"""
        try:
            # Load datasets
            fake_news = pd.read_csv(fake_file)
            real_news = pd.read_csv(real_file)
            
            # Add labels
            fake_news['label'] = 1  # 1 for fake news
            real_news['label'] = 0  # 0 for real news
            
            # Combine datasets
            data = pd.concat([fake_news, real_news], ignore_index=True)
            
            # Shuffle the data
            data = data.sample(frac=1, random_state=42).reset_index(drop=True)
            
            print(f"Dataset loaded successfully!")
            print(f"Fake news samples: {len(fake_news)}")
            print(f"Real news samples: {len(real_news)}")
            print(f"Total samples: {len(data)}")
            
            return data
        
        except FileNotFoundError:
            print("Error: CSV files not found. Please download the dataset from:")
            print("https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset")
            print("And place Fake.csv and True.csv in your working directory.")
            return None
    
    def simple_preprocess_text(self, text):
        """Simpler text preprocessing that doesn't rely on punkt_tab"""
        if isinstance(text, str):
            # Convert to lowercase
            text = text.lower()
            
            # Remove special characters and digits
            text = re.sub(r'[^a-zA-Z\s]', '', text)
            
            # Simple tokenization without NLTK punkt
            tokens = text.split()
            
            # Remove stopwords and lemmatize
            tokens = [self.lemmatizer.lemmatize(word) for word in tokens 
                     if word not in self.stop_words and len(word) > 2]
            
            return ' '.join(tokens)
        return ''
    
    def prepare_data(self, data, sample_size=10000):
        """Prepare data for training with optional sampling"""
        # Sample data if too large (for faster processing)
        if len(data) > sample_size:
            data = data.sample(n=sample_size, random_state=42)
        
        # Preprocess text
        print("Preprocessing text...")
        data['cleaned_text'] = data['text'].apply(self.simple_preprocess_text)
        
        # Remove empty texts after preprocessing
        data = data[data['cleaned_text'].str.len() > 0]
        
        # Split features and labels
        X = data['cleaned_text']
        y = data['label']
        
        # Vectorize text
        print("Vectorizing text...")
        X_vectorized = self.vectorizer.fit_transform(X)
        
        return X_vectorized, y, data
    
    def train_models(self, X, y):
        """Train and evaluate multiple models"""
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        # Train and evaluate each model
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Store results
            self.results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'f1_score': f1,
                'predictions': y_pred,
                'true_labels': y_test
            }
            
            print(f"{name} Results:")
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"F1-Score: {f1:.4f}")
    
    def plot_results(self):
        """Plot comparison of model results"""
        metrics = ['accuracy', 'precision', 'f1_score']
        models = list(self.results.keys())
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        for i, metric in enumerate(metrics):
            values = [self.results[model][metric] for model in models]
            axes[i].bar(models, values, color=['blue', 'green', 'red'])
            axes[i].set_title(f'{metric.capitalize()} Comparison')
            axes[i].set_ylabel(metric.capitalize())
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for j, v in enumerate(values):
                axes[i].text(j, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def plot_confusion_matrix(self, model_name):
        """Plot confusion matrix for a specific model"""
        if model_name in self.results:
            cm = confusion_matrix(
                self.results[model_name]['true_labels'],
                self.results[model_name]['predictions']
            )
            
            plt.figure(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=['Real', 'Fake'], 
                       yticklabels=['Real', 'Fake'])
            plt.title(f'Confusion Matrix - {model_name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.show()
        else:
            print(f"Model {model_name} not found in results.")
    
    def get_best_model(self):
        """Return the best model based on F1-score"""
        best_model = None
        best_score = -1
        
        for name, result in self.results.items():
            if result['f1_score'] > best_score:
                best_score = result['f1_score']
                best_model = name
        
        return best_model, self.results[best_model]
    
    def predict_news(self, text, model_name=None):
        """Predict whether a news article is fake or real"""
        if model_name is None:
            model_name, _ = self.get_best_model()
        
        if model_name in self.results:
            # Preprocess text
            cleaned_text = self.simple_preprocess_text(text)
            
            # Vectorize
            text_vectorized = self.vectorizer.transform([cleaned_text])
            
            # Predict
            prediction = self.results[model_name]['model'].predict(text_vectorized)[0]
            probability = self.results[model_name]['model'].predict_proba(text_vectorized)[0]
            
            result = {
                'prediction': 'FAKE' if prediction == 1 else 'REAL',
                'confidence': max(probability),
                'fake_probability': probability[1],
                'real_probability': probability[0]
            }
            
            return result
        else:
            print(f"Model {model_name} not found.")
            return None

# Main execution
if __name__ == "__main__":
    # Initialize detector
    detector = FakeNewsDetector()
    
    # Load data
    data = detector.load_data('Fake.csv', 'True.csv')
    
    if data is not None:
        # Prepare data (using smaller sample for faster processing)
        X, y, processed_data = detector.prepare_data(data, sample_size=5000)
        
        # Train and evaluate models
        detector.train_models(X, y)
        
        # Display results
        print("\n" + "="*50)
        print("FINAL RESULTS COMPARISON")
        print("="*50)
        
        for model_name, results in detector.results.items():
            print(f"\n{model_name}:")
            print(f"  Accuracy:  {results['accuracy']:.4f}")
            print(f"  Precision: {results['precision']:.4f}")
            print(f"  F1-Score:  {results['f1_score']:.4f}")
        
        # Get best model
        best_model, best_results = detector.get_best_model()
        print(f"\nBest Model: {best_model} (F1-Score: {best_results['f1_score']:.4f})")
        
        # Plot results
        detector.plot_results()
        
        # Plot confusion matrix for best model
        detector.plot_confusion_matrix(best_model)
        
        # Example prediction
        print("\n" + "="*50)
        print("EXAMPLE PREDICTION")
        print("="*50)
        
        example_text = """
        Scientists have discovered that drinking coffee can make you live forever. 
        A new study shows that people who drink 10 cups of coffee daily never die.
        This groundbreaking research was conducted by the International Coffee Institute.
        """
        
        prediction = detector.predict_news(example_text)
        print(f"Example text: {example_text[:100]}...")
        print(f"Prediction: {prediction['prediction']}")
        print(f"Confidence: {prediction['confidence']:.2%}")
        print(f"Fake probability: {prediction['fake_probability']:.2%}")
        print(f"Real probability: {prediction['real_probability']:.2%}")