from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

words = [
    "connect",
    "connected",
    "connecting",
    "connections",
    "cancel",
    "cancelling",
]

for word in words:
    print(word, "->", stemmer.stem(word))
