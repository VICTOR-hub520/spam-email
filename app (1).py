
import streamlit as st
import joblib
import re
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from scipy.sparse import hstack
import numpy as np

# Ensure NLTK data is available
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Load the saved SVM model and TF-IDF vectorizer
svm_model = joblib.load('svm_model.joblib')
tfidf = joblib.load('tfidf_vectorizer.joblib')

# Redefine text cleaning and feature engineering functions
ps = PorterStemmer()

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = word_tokenize(text)
    words = [word for word in words if word not in stopwords.words('english')]
    words = [ps.stem(word) for word in words]
    return " ".join(words)

def contains_url(text):
    url_pattern = re.compile(r'https?://(?:www\.)?\S+\.\S+')
    return 1 if url_pattern.search(text) else 0

phishing_keywords = ['urgent', 'verify', 'account', 'security', 'alert', 'compromised', 'suspicious', 'action', 'require', 'immediately', 'login']

def count_phishing_keywords(text, keywords):
    text = text.lower()
    count = 0
    for keyword in keywords:
        count += text.count(keyword)
    return count

def predict_message_all_combined(model, vectorizer, message):
    cleaned_message = clean_text(message)
    vectorized_message = vectorizer.transform([cleaned_message])
    has_url_feature = np.array([[contains_url(message)]])
    message_length = np.array([[len(message)]])
    phishing_keyword_count = np.array([[count_phishing_keywords(message, phishing_keywords)]])

    all_combined_message_features = hstack([
        vectorized_message,
        has_url_feature,
        message_length,
        phishing_keyword_count
    ])
    prediction = model.predict(all_combined_message_features)
    return 'Spam' if prediction[0] == 1 else 'Ham'

# --- Streamlit Application ---
st.title('Spam/Ham Message Classifier')
st.write('Enter a message below to classify it as Spam or Ham.')

# Message input from user
user_message = st.text_area('Enter your message here:', '')

if st.button('Classify'):
    if user_message:
        prediction = predict_message_all_combined(svm_model, tfidf, user_message)
        st.success(f'The message is: **{prediction}**')
    else:
        st.warning('Please enter a message to classify.')
