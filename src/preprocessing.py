import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

NEGATION_WORDS = {"not", "no", "never", "n't"}


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(text)

    processed_tokens = []
    skip_next = False

    for i, token in enumerate(tokens):
        if skip_next:
            skip_next = False
            continue

        if token in NEGATION_WORDS and i + 1 < len(tokens):
            negated = f"not_{tokens[i + 1]}"
            processed_tokens.append(negated)
            skip_next = True
        else:
            if token not in stop_words:
                processed_tokens.append(lemmatizer.lemmatize(token))

    return " ".join(processed_tokens)
