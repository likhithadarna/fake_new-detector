import pandas as pd
import numpy as np
import re
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = pd.read_csv(r"C:\Users\LENOVO\OneDrive\Desktop\python\news.csv")

print("Dataset Preview:")
print(data.head())

# 2. Text Cleaning Function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\d', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

data['text'] = data['text'].apply(clean_text)

# 3. Split data
X = data['text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Model Training
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# 6. Prediction
y_pred = model.predict(X_test_vec)

# 7. Evaluation
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))

# 8. Custom Prediction Function
def predict_news(news):
    news = clean_text(news)
    vector = vectorizer.transform([news])
    prediction = model.predict(vector)
    return prediction[0]

# 9. Test with user input
while True:
    user_input = input("\nEnter news (or 'exit'): ")
    if user_input.lower() == 'exit':
        break
    result = predict_news(user_input)
    print("Prediction:", result)