"""Text preprocessing for sentiment analysis.
"""

import re
import logging

logger = logging.getLogger(__name__)

#Words that must not be stripped because they flip or carry sentiment
SENTIMENT_CRITICAL = frozenset({
    "no", "not", "never", "nor", "none", "cannot", "cant", "couldnt",
    "didnt", "doesnt", "dont", "hardly", "isnt", "neither", "nothing",
    "wasnt", "werent", "wont", "wouldnt", "aint", "very", "too", "so",
    "more", "most", "much", "really", "just", "but", "only"
})

#Generic stop list that is small since TF-IDF down weights common tokens already
_GENERIC_STOP = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for",
    "with", "as", "by", "from", "this", "that", "these", "those", "is",
    "are", "was", "were", "be", "been", "being", "it", "its", "they",
    "them", "their", "he", "she", "his", "her", "i", "you", "we", "my"
})

#Final stop lost
STOP_WORDS = _GENERIC_STOP - SENTIMENT_CRITICAL

#Strip HTML tags before tokenising
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")

def clean_text(text: str) -> str:
    #Lowercase, strip HTML/punctuation, drop generic stop words
    if not isinstance(text, str):
        raise TypeError(f"Expected str. Received: {type(text).__name__}")
    text = text.lower()
    text = _HTML_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    tokens = []
    for txt in text.split():
        if txt not in STOP_WORDS:
            tokens.append(txt)
    return " ".join(tokens)