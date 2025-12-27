import re
import string
from nltk.corpus import stopwords

# Load English stopwords
STOP_WORDS = set(stopwords.words("english"))


def clean_text(text):
    """
    Clean a single text document.
    """

    # 1. Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # 2. Convert to lowercase
    text = text.lower()

    # 3. Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # 4. Remove stopwords
    words = text.split()
    words = [word for word in words if word not in STOP_WORDS]

    # 5. Remove extra spaces
    text = " ".join(words)

    return text
