import pandas as pd
import numpy as np
import re 
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from wordcloud import WordCloud
import matplotlib.pyplot as plt

tw = pd.read_csv(r'C:\Users\lenovo\Desktop\Data Visualisation\Part2\TwitterDataset.csv')
print(tw.head())
print(tw.info())

#Convert text column to string type
tw['text'] = tw['text'].astype(str)
# Text cleaning function
def clean_test(text):
    text = text.lower()  # Lowercase
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)  # Remove URLs
    text = re.sub(r'\@\w+|\#','', text)  # Remove mentions and hashtags
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text)  # Remove punctuation
    text = re.sub(r'\n', ' ', text)  # Remove newlines
    text = re.sub(r'\w*\d\w*', '', text)  # Remove words containing numbers
    return text

# Apply text cleaning
tw['clean_text'] = tw['text'].apply(clean_test)
#create document term matrix
vectorizer = CountVectorizer(stop_words='english', min_df=5)  # Adjust min_df as needed
x = vectorizer.fit_transform(tw['clean_text'])
y = tw['sentiment']
#Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=55)

#Train the Naive Bayes model
model = MultinomialNB()
model.fit(X_train, y_train)
pred = model.predict(X_test)

# Evaluate the model
print("Accuracy:", accuracy_score(y_test, pred))    
print("Classification Report:\n", classification_report(y_test, pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, pred))

#Word Cloud Visualization
all_words = ' '.join([text for text in tw['clean_text']])
wordcloud = WordCloud(width=800, height=400, random_state=42).generate(all_words)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.show()