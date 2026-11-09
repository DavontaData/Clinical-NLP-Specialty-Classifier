import re
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# Download required NLTK resources
for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(resource, quiet=True)


# Initialize preprocessing tools
stop_words = set(stopwords.words("english"))

# Preserve clinical negations
negations = {"no", "not", "nor", "never", "without", "against"}

stop_words = stop_words - negations

lemmatizer = WordNetLemmatizer()


def preprocess_clinical_text(text):

    
    text = text.lower()

    
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    
    text = re.sub(r"\s+", " ", text).strip()

    
    tokens = word_tokenize(text)

    
    tokens = [
        lemmatizer.lemmatize(word)
        for word in tokens
        if word not in stop_words
    ]

    return " ".join(tokens)
