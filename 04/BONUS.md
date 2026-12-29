# Bonus. More ways to represent text

- **Stemming** removes endings using rules. A stem can be useful for search even if it is not a word. Compare NLTK's PorterStemmer with spaCy's lemmatizer on “studies,” “studying,” and “studied.”
- **Part-of-speech tagging** labels a word's grammatical use, such as noun or verb. Compare the two uses of “book” in “Book an appointment” and “Read the book” using spaCy's `token.pos_`.
- **N-grams** keep short adjacent sequences. A bigram can preserve “no fever” as one feature. Large n-gram vocabularies add many rare features, so compare search results on the same queries before committing to the change.
- **Static word vectors** represent words by learned associations. Compare them with sentence and passage representations in Week 07.
- **Clinical pipelines** such as scispaCy and medspaCy support domain-specific concepts. Before applying one, inspect how it handles negation, past history, and which person a finding describes.
