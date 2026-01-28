import pickle
import re
from flask import Flask, render_template, request
from nltk.corpus import stopwords
import os
import nltk
nltk.download('stopwords')

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

stop_words = stopwords.words('english')

def clean_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return ' '.join(words)

@app.route('/', methods=['GET', 'POST'])
def home():
    result = ""
    if request.method == 'POST':
        news = request.form['news']
        cleaned_news = clean_text(news)
        vectorized_news = vectorizer.transform([cleaned_news])
        prediction = model.predict(vectorized_news)

        if prediction[0] == 1:
            result = "✅ REAL NEWS"
        else:
            result = "❌ FAKE NEWS"

    return render_template('index.html', result=result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
