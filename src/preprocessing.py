import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stop_words = ENGLISH_STOP_WORDS

#Cleans text by lowercasing, removing punctuation and numbers, tokenising words and removing stopwords
def clean_text(txt):
    txt = txt.lower()
    txt = re.sub(r'[^a-z\s]', '', txt)
    tokens = txt.split()
    cleaned_tokens = []
    for word in tokens:
        if word not in stop_words:
            cleaned_tokens.append(word)
    return " ".join(cleaned_tokens)