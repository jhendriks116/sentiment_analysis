from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def build_vectoriser():
    #Converts text into numerical vectors
    return TfidfVectorizer(
    max_features = 5000,
    ngram_range = (1, 2)
)

def build_model():
    #Logistic Regression Classifier to train model
    return LogisticRegression(max_iter = 1000)