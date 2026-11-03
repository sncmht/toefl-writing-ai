import re
import numpy as np
import pandas as pd
import nltk

# Download required NLTK tagger data (on first run)
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

TRANSITION_WORDS = {
    # Cause & Effect
    "therefore", "consequently", "thus", "hence", "as a result", "accordingly", 
    "for this reason", "subsequently", "owing to this", "due to this",

    # Contrast & Concession
    "however", "nevertheless", "nonetheless", "conversely", "on the other hand", 
    "in contrast", "meanwhile", "whereas", "although", "even though", 
    "despite", "notwithstanding", "admittedly", "alternatively",

    # Addition & Similarity
    "furthermore", "moreover", "additionally", "in addition", "besides", 
    "similarly", "likewise", "in the same vein", "not only", "as well",

    # Exemplification
    "for example", "for instance", "to illustrate", "specifically", 
    "such as", "namely", "in particular",

    # Emphasis
    "indeed", "in fact", "certainly", "undoubtedly", "above all", 
    "significantly", "notably",

    # Summary & Conclusion
    "in conclusion", "to summarize", "in summary", "overall", "ultimately", 
    "to conclude", "in brief", "on balance", "in short"
}

def extract_linguistic_features(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        return {
            "word_count": 0, "char_count": 0, "sentence_count": 0, "paragraph_count": 0,
            "avg_word_len": 0.0, "avg_sentence_len": 0.0, "sentence_len_std": 0.0,
            "ttr": 0.0, "root_ttr": 0.0, "long_word_ratio": 0.0,
            "transition_count": 0, "transition_density": 0.0, "comma_density": 0.0,
            "adjective_count": 0, "adjective_density": 0.0,
            "adverb_count": 0, "adverb_density": 0.0
        }

    text_clean = text.strip()
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n|\r\n\s*\r\n', text_clean) if p.strip()]
    paragraph_count = max(1, len(paragraphs))

    sentences = [s.strip() for s in re.split(r'[.!?]+', text_clean) if s.strip()]
    sentence_count = max(1, len(sentences))

    words = re.findall(r'\b[a-zA-Z]+\b', text_clean.lower())
    word_count = len(words)

    if word_count == 0:
        return extract_linguistic_features("")

    unique_words = set(words)
    word_lengths = [len(w) for w in words]
    sent_lengths = [len(re.findall(r'\b[a-zA-Z]+\b', s)) for s in sentences]

    # Lexical Diversity
    ttr = len(unique_words) / word_count
    root_ttr = len(unique_words) / np.sqrt(word_count)

    # Ratio of words longer than 6 characters
    long_words = sum(1 for w in words if len(w) > 6)
    long_word_ratio = long_words / word_count

    # Transition Word Analysis
    text_lower = text_clean.lower()
    transition_count = sum(1 for tw in TRANSITION_WORDS if re.search(r'\b' + re.escape(tw) + r'\b', text_lower))
    transition_density = (transition_count / sentence_count) * 100

    # Punctuation / Syntactic Analysis
    comma_count = text_clean.count(',')
    comma_density = comma_count / sentence_count

    # POS Tagger (Adjective and Adverb Analysis)
    try:
        tokens = nltk.word_tokenize(text_clean)
        pos_tags = nltk.pos_tag(tokens)
        
        # JJ = Adjective, JJR = Comparative Adjective, JJS = Superlative Adjective
        adj_count = sum(1 for word, tag in pos_tags if tag in ['JJ', 'JJR', 'JJS'])
        # RB = Adverb, RBR = Comparative Adverb, RBS = Superlative Adverb
        adv_count = sum(1 for word, tag in pos_tags if tag in ['RB', 'RBR', 'RBS'])
    except Exception:
        adj_count, adv_count = 0, 0

    adj_density = (adj_count / word_count) * 100 if word_count > 0 else 0.0
    adv_density = (adv_count / word_count) * 100 if word_count > 0 else 0.0

    return {
        "word_count": word_count,
        "char_count": len(text_clean),
        "sentence_count": sentence_count,
        "paragraph_count": paragraph_count,
        "avg_word_len": float(np.mean(word_lengths)),
        "avg_sentence_len": float(np.mean(sent_lengths)),
        "sentence_len_std": float(np.std(sent_lengths)) if len(sent_lengths) > 1 else 0.0,
        "ttr": float(ttr),
        "root_ttr": float(root_ttr),
        "long_word_ratio": float(long_word_ratio),
        "transition_count": transition_count,
        "transition_density": float(transition_density),
        "comma_density": float(comma_density),
        "adjective_count": adj_count,
        "adjective_density": float(adj_density),
        "adverb_count": adv_count,
        "adverb_density": float(adv_density)
    }

def extract_features_df(texts) -> pd.DataFrame:
    features = [extract_linguistic_features(t) for t in texts]
    return pd.DataFrame(features)