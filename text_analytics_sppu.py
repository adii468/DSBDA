# ============================================================
#  SPPU TE Computer Engineering - Text Analytics Practical
#  Topics: Tokenization, POS Tagging, Stop Word Removal,
#          Stemming, Lemmatization, TF-IDF
# ============================================================

import nltk
import pandas as pd
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.tag import pos_tag
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer

# ─────────────────────────────────────────────────────────────
# SAMPLE DOCUMENTS  (you can change these)
# ─────────────────────────────────────────────────────────────
corpus = [
    "Natural Language Processing enables computers to understand human language and extract meaningful information from text data.",
    "Machine learning algorithms are widely used in text classification, sentiment analysis, and named entity recognition tasks.",
    "Text preprocessing involves tokenization, stop word removal, stemming, and lemmatization to clean raw text data.",
    "Deep learning models such as transformers have revolutionized natural language processing and text understanding.",
    "Information retrieval systems use TF-IDF to rank documents based on their relevance to a given query."
]

# We do preprocessing steps on the FIRST document
sample_doc = corpus[0]

print("=" * 65)
print("    SPPU TE COMP — TEXT ANALYTICS PRACTICAL")
print("=" * 65)
print(f"\nSample Document:\n  \"{sample_doc}\"\n")


# ─────────────────────────────────────────────────────────────
# STEP 1: TOKENIZATION
# ─────────────────────────────────────────────────────────────
print("=" * 65)
print("STEP 1: TOKENIZATION")
print("=" * 65)

word_tokens    = word_tokenize(sample_doc)       # split into words
sentence_tokens = sent_tokenize(sample_doc)      # split into sentences

print("\n Word Tokens:")
print(word_tokens)

print("\n Sentence Tokens:")
for i, s in enumerate(sentence_tokens, 1):
    print(f"  Sentence {i}: {s}")

print(f"\n Total Word Tokens    : {len(word_tokens)}")
print(f" Total Sentence Tokens: {len(sentence_tokens)}")


# ─────────────────────────────────────────────────────────────
# STEP 2: POS TAGGING
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 2: POS (Part-Of-Speech) TAGGING")
print("=" * 65)

pos_tags = pos_tag(word_tokens)     # returns list of (word, tag) tuples

# Full names for common tags
tag_meanings = {
    "NN"  : "Noun (singular)",
    "NNS" : "Noun (plural)",
    "NNP" : "Proper Noun",
    "VB"  : "Verb (base form)",
    "VBZ" : "Verb (3rd person singular)",
    "VBG" : "Verb (gerund/present participle)",
    "VBD" : "Verb (past tense)",
    "JJ"  : "Adjective",
    "RB"  : "Adverb",
    "IN"  : "Preposition / Conjunction",
    "DT"  : "Determiner",
    "PRP" : "Personal Pronoun",
    "CC"  : "Coordinating Conjunction",
    "CD"  : "Cardinal Number",
    "MD"  : "Modal",
}

print(f"\n  {'Word':<20} {'Tag':<8} {'Meaning'}")
print(f"  {'─'*19} {'─'*7} {'─'*30}")
for word, tag in pos_tags:
    meaning = tag_meanings.get(tag, "Other")
    print(f"  {word:<20} {tag:<8} {meaning}")


# ─────────────────────────────────────────────────────────────
# STEP 3: STOP WORD REMOVAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 3: STOP WORD REMOVAL")
print("=" * 65)

stop_words = set(stopwords.words('english'))   # load NLTK English stopwords

# Keep only alphabetic tokens that are NOT stop words
filtered_tokens = [
    word for word in word_tokens
    if word.isalpha() and word.lower() not in stop_words
]

removed_tokens = [
    word for word in word_tokens
    if not word.isalpha() or word.lower() in stop_words
]

print(f"\n  Original tokens  ({len(word_tokens)}): {word_tokens}")
print(f"\n  Removed tokens   ({len(removed_tokens)}): {removed_tokens}")
print(f"\n  Filtered tokens  ({len(filtered_tokens)}): {filtered_tokens}")
print(f"\n  Vocabulary reduced from {len(word_tokens)} → {len(filtered_tokens)} tokens")


# ─────────────────────────────────────────────────────────────
# STEP 4: STEMMING
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 4: STEMMING  (Porter Stemmer)")
print("=" * 65)

stemmer = PorterStemmer()

stemmed_tokens = [stemmer.stem(word) for word in filtered_tokens]

print(f"\n  {'Original Token':<22} {'Stemmed Form':<20} {'Changed?'}")
print(f"  {'─'*21} {'─'*19} {'─'*10}")
for orig, stem in zip(filtered_tokens, stemmed_tokens):
    changed = "✓" if orig.lower() != stem else ""
    print(f"  {orig:<22} {stem:<20} {changed}")

print(f"\n  Stemmed tokens: {stemmed_tokens}")


# ─────────────────────────────────────────────────────────────
# STEP 5: LEMMATIZATION
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 5: LEMMATIZATION  (WordNet Lemmatizer)")
print("=" * 65)

lemmatizer = WordNetLemmatizer()

# Lemmatize as nouns (n) and verbs (v) for better results
lemma_tokens_n = [lemmatizer.lemmatize(word, pos='n') for word in filtered_tokens]
lemma_tokens_v = [lemmatizer.lemmatize(word, pos='v') for word in filtered_tokens]

# Use verb lemma if it changed, else noun lemma
lemma_tokens = []
for word, ln, lv in zip(filtered_tokens, lemma_tokens_n, lemma_tokens_v):
    if lv != word.lower():
        lemma_tokens.append(lv)
    else:
        lemma_tokens.append(ln)

print(f"\n  {'Original Token':<22} {'Noun Lemma':<18} {'Verb Lemma':<18} {'Final Lemma'}")
print(f"  {'─'*21} {'─'*17} {'─'*17} {'─'*15}")
for orig, ln, lv, lf in zip(filtered_tokens, lemma_tokens_n, lemma_tokens_v, lemma_tokens):
    print(f"  {orig:<22} {ln:<18} {lv:<18} {lf}")

print(f"\n  Lemmatized tokens: {lemma_tokens}")


# ─────────────────────────────────────────────────────────────
# QUICK COMPARISON: Stemming vs Lemmatization
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("COMPARISON: Stemming vs Lemmatization")
print("=" * 65)
print(f"\n  {'Original':<22} {'Stemmed':<20} {'Lemmatized'}")
print(f"  {'─'*21} {'─'*19} {'─'*15}")
for o, s, l in zip(filtered_tokens, stemmed_tokens, lemma_tokens):
    print(f"  {o:<22} {s:<20} {l}")


# ─────────────────────────────────────────────────────────────
# STEP 6: TF-IDF  (across all 5 documents)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 6: TF-IDF — DOCUMENT REPRESENTATION")
print("=" * 65)

# sklearn's TfidfVectorizer handles preprocessing + TF-IDF in one shot
vectorizer = TfidfVectorizer(
    stop_words='english',   # remove stop words automatically
    lowercase=True,         # convert to lowercase
    use_idf=True,           # enable IDF weighting
    smooth_idf=True         # add 1 to avoid division by zero
)

# Fit on all 5 documents and transform to TF-IDF matrix
tfidf_matrix = vectorizer.fit_transform(corpus)

# Feature names (vocabulary)
feature_names = vectorizer.get_feature_names_out()

# Convert to DataFrame for pretty display
tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=feature_names,
    index=[f"Doc{i+1}" for i in range(len(corpus))]
)

# ── Display TF-IDF scores for Document 1 ──
doc1_scores = tfidf_df.loc['Doc1'].sort_values(ascending=False)
doc1_nonzero = doc1_scores[doc1_scores > 0]

print("\n  TF-IDF Scores for Document 1 (top terms):")
print(f"\n  {'Term':<22} {'TF-IDF Score':>14}  {'Bar'}")
print(f"  {'─'*21} {'─'*14}  {'─'*30}")
max_score = doc1_nonzero.max()
for term, score in doc1_nonzero.items():
    bar_len = int(score / max_score * 30)
    bar = "█" * bar_len
    print(f"  {term:<22} {score:>14.4f}  {bar}")

# ── Full TF-IDF Matrix (all docs × all terms) ──
print("\n  Full TF-IDF Matrix (all 5 documents × vocabulary):")
print(f"  Shape: {tfidf_matrix.shape}  ({tfidf_matrix.shape[0]} docs × {tfidf_matrix.shape[1]} terms)\n")
print(tfidf_df.to_string())

# ── Top 5 terms per document ──
print("\n\n  Top 5 Most Significant Terms per Document:")
print(f"  {'─'*60}")
for doc_id in tfidf_df.index:
    top5 = tfidf_df.loc[doc_id].sort_values(ascending=False).head(5)
    terms = ", ".join([f"{t}({s:.3f})" for t, s in top5.items() if s > 0])
    print(f"  {doc_id}: {terms}")

print("\n" + "=" * 65)
print("  Practical Complete! All 6 steps executed successfully.")
print("=" * 65)
