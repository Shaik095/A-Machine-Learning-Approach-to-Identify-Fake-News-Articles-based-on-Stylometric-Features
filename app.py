from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import pickle
import os
from datetime import datetime
import json

app = Flask(__name__)
app.secret_key = 'fake_news_detection_secret_key_2023'

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class FakeNewsDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.is_trained = False
        self.accuracy = 0.0
        
    def extract_stylometric_features(self, text):
        """Extract stylometric features from text"""
        if not text or pd.isna(text):
            return {}
            
        text = str(text).lower()
        
        features = {}
        
        # Basic text statistics
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        features['sentence_count'] = len(re.split(r'[.!?]+', text))
        features['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
        features['avg_sentence_length'] = features['word_count'] / features['sentence_count'] if features['sentence_count'] > 0 else 0
        
        # Punctuation analysis
        features['exclamation_count'] = text.count('!')
        features['question_count'] = text.count('?')
        features['comma_count'] = text.count(',')
        features['period_count'] = text.count('.')
        
        # Capitalization patterns
        features['uppercase_ratio'] = sum(1 for c in text if c.isupper()) / len(text) if len(text) > 0 else 0
        features['title_case_words'] = len([word for word in text.split() if word.istitle()])
        
        # Readability indicators
        features['long_words'] = len([word for word in text.split() if len(word) > 6])
        features['short_words'] = len([word for word in text.split() if len(word) < 4])
        
        # Emotional indicators
        emotional_words = ['amazing', 'incredible', 'shocking', 'unbelievable', 'stunning', 'outrageous']
        features['emotional_words'] = sum(text.count(word) for word in emotional_words)
        
        # URL and number presence
        features['has_url'] = 1 if 'http' in text or 'www.' in text else 0
        features['number_count'] = len(re.findall(r'\d+', text))
        
        return features
    
    def preprocess_text(self, text):
        """Preprocess text for TF-IDF vectorization"""
        if not text or pd.isna(text):
            return ""
            
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def generate_dummy_data(self):
        """Generate dummy training data for demonstration"""
        fake_news_samples = [
            "BREAKING: Scientists discover that the moon landing was completely faked in a Hollywood studio! The government has been lying to us for decades.",
            "SHOCKING: This one simple trick will make you lose 50 pounds in a week! Doctors hate this secret method.",
            "URGENT: The new vaccine contains microchips that will track your every move! Wake up people!",
            "UNBELIEVABLE: Local man discovers ancient alien technology in his backyard that changes everything we know about history.",
            "EXPOSED: Major corporation admits to poisoning our water supply with chemicals that cause cancer in 90% of people.",
            "INCREDIBLE: Woman finds secret message in her DNA that reveals she's actually a descendant of alien royalty.",
            "DEVASTATING: New study proves that 99% of all news media is controlled by lizard people from another dimension.",
            "MIND-BLOWING: This ancient herbal remedy cures all diseases instantly! Big Pharma doesn't want you to know!",
            "TERRIFYING: Government admits to using weather control technology to create natural disasters and control populations.",
            "REVOLUTIONARY: This simple household item can generate unlimited free energy! Energy companies are panicking!"
        ]
        
        real_news_samples = [
            "The Federal Reserve announced today that it will maintain current interest rates following its monthly meeting. The decision comes after careful consideration of economic indicators.",
            "A new study published in the Journal of Medicine shows that regular exercise can reduce the risk of heart disease by up to 30 percent in middle-aged adults.",
            "The city council approved a new budget allocation for infrastructure improvements, including road repairs and public transportation upgrades.",
            "Researchers at Stanford University have developed a new algorithm that can detect early signs of Alzheimer's disease with 85% accuracy.",
            "The local school district reported improved test scores this year, with mathematics and reading scores showing significant gains across all grade levels.",
            "The National Weather Service issued a winter storm warning for the northeastern region, predicting heavy snowfall and strong winds.",
            "A bipartisan group of lawmakers introduced legislation aimed at improving cybersecurity measures for critical infrastructure systems.",
            "The unemployment rate dropped to 3.8% last month, according to the latest report from the Bureau of Labor Statistics.",
            "Scientists discovered a new species of butterfly in the Amazon rainforest, marking the first such discovery in over a decade.",
            "The city's public library system announced extended hours and new digital resources to better serve community members."
        ]
        
        # Create dataset
        texts = fake_news_samples + real_news_samples
        labels = [1] * len(fake_news_samples) + [0] * len(real_news_samples)  # 1 for fake, 0 for real
        
        return texts, labels
    
    def train_model(self):
        """Train the fake news detection model"""
        # Generate dummy data
        texts, labels = self.generate_dummy_data()
        
        # Extract stylometric features
        stylometric_features = []
        processed_texts = []
        
        for text in texts:
            features = self.extract_stylometric_features(text)
            stylometric_features.append(list(features.values()))
            processed_texts.append(self.preprocess_text(text))
        
        # Create feature matrix
        stylometric_df = pd.DataFrame(stylometric_features)
        
        # TF-IDF features
        tfidf_features = self.vectorizer.fit_transform(processed_texts)
        tfidf_df = pd.DataFrame(tfidf_features.toarray())
        
        # Combine features
        combined_features = pd.concat([stylometric_df, tfidf_df], axis=1)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            combined_features, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Train model
        self.model.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.is_trained = True
        
        return self.accuracy
    
    def predict(self, text):
        """Predict if text is fake news"""
        if not self.is_trained:
            self.train_model()
        
        # Extract features
        stylometric_features = self.extract_stylometric_features(text)
        processed_text = self.preprocess_text(text)
        
        # Create feature matrix
        stylometric_df = pd.DataFrame([list(stylometric_features.values())])
        tfidf_features = self.vectorizer.transform([processed_text])
        tfidf_df = pd.DataFrame(tfidf_features.toarray())
        
        # Combine features
        combined_features = pd.concat([stylometric_df, tfidf_df], axis=1)
        
        # Ensure same number of features as training
        if combined_features.shape[1] != self.model.n_features_in_:
            # Pad with zeros if needed
            if combined_features.shape[1] < self.model.n_features_in_:
                padding = pd.DataFrame(np.zeros((1, self.model.n_features_in_ - combined_features.shape[1])))
                combined_features = pd.concat([combined_features, padding], axis=1)
            else:
                combined_features = combined_features.iloc[:, :self.model.n_features_in_]
        
        # Predict
        prediction = self.model.predict(combined_features)[0]
        probability = self.model.predict_proba(combined_features)[0]
        
        return {
            'prediction': 'Fake News' if prediction == 1 else 'Real News',
            'confidence': max(probability) * 100,
            'fake_probability': probability[1] * 100,
            'real_probability': probability[0] * 100
        }

# Initialize the detector
detector = FakeNewsDetector()

@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        # Dummy login - accept any email and password
        if email and password:
            session['user_id'] = email
            session['username'] = email.split('@')[0]  # Use part before @ as username
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Please enter both email and password', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out successfully', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # Train model if not already trained
    if not detector.is_trained:
        accuracy = detector.train_model()
    else:
        accuracy = detector.accuracy
    
    return render_template('dashboard.html', accuracy=accuracy)

@app.route('/introduction')
def introduction():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('introduction.html')

@app.route('/visualization')
def visualization():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('visualization.html')

@app.route('/graphs')
def graphs():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('graphs.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    text = request.form.get('text', '')
    if not text.strip():
        flash('Please enter some text to analyze', 'error')
        return redirect(url_for('dashboard'))
    
    try:
        result = detector.predict(text)
        return render_template('dashboard.html', 
                             prediction_result=result, 
                             input_text=text,
                             accuracy=detector.accuracy)
    except Exception as e:
        flash(f'Error processing text: {str(e)}', 'error')
        return redirect(url_for('dashboard'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    if 'user_id' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    data = request.get_json()
    text = data.get('text', '')
    
    if not text.strip():
        return jsonify({'error': 'No text provided'}), 400
    
    try:
        result = detector.predict(text)
        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
