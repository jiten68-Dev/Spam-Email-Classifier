import math
import re
from collections import Counter
import numpy as np


# Light stopword list that intentionally KEEPS context/negation words
# such as "no", "not", "never", "you", "your", "if", "will".
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "it", "its", "this", "that", "these", "those", "am",
    "do", "does", "did", "so", "than", "too", "very", "just", "into",
    "about", "over", "after", "up", "out", "down", "then", "there", "here"
}


class TfidfVectorizer:
    """
    Lightweight pure-NumPy TF-IDF vectorizer supporting unigrams and bigrams,
    sublinear TF scaling, smoothed IDF, min_df pruning, and L2 normalization.
    """

    def __init__(self, ngram_range=(1, 2), min_df=2, max_features=12000, sublinear_tf=True, stop_words=None):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.stop_words = STOP_WORDS if stop_words is None else set(stop_words)
        self.vocabulary_ = {}
        self.id_to_term_ = []
        self.idf_ = None

    def _extract_ngrams(self, text):
        tokens = re.findall(r'\b[a-z]{2,}\b', str(text).lower())
        filtered = [t for t in tokens if t not in self.stop_words]
        if not filtered:
            filtered = tokens

        grams = []
        min_n, max_n = self.ngram_range
        length = len(filtered)
        for n in range(min_n, max_n + 1):
            if n == 1:
                grams.extend(filtered)
            elif length >= n:
                for i in range(length - n + 1):
                    grams.append(" ".join(filtered[i:i + n]))
        return grams

    def fit(self, documents):
        n_docs = len(documents)
        df_counts = Counter()

        for doc in documents:
            seen = set(self._extract_ngrams(doc))
            for term in seen:
                df_counts[term] += 1

        # Filter by min_df and keep top max_features by document frequency
        eligible = [(term, df) for term, df in df_counts.items() if df >= self.min_df]
        eligible.sort(key=lambda x: (-x[1], x[0]))
        if self.max_features:
            eligible = eligible[:self.max_features]

        self.id_to_term_ = [term for term, _ in eligible]
        self.vocabulary_ = {term: idx for idx, term in enumerate(self.id_to_term_)}
        self.idf_ = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in eligible],
            dtype=np.float64
        )
        return self

    def transform_sparse(self, documents):
        """
        Return a list of sparse dicts {term_index: l2_normalized_tfidf_weight}.
        Memory-efficient for thousands of documents without requiring scipy.
        """
        rows = []
        for doc in documents:
            counts = Counter(self._extract_ngrams(doc))
            vec = {}
            norm_sq = 0.0
            for term, tf in counts.items():
                idx = self.vocabulary_.get(term)
                if idx is not None:
                    tf_val = (1.0 + math.log(tf)) if self.sublinear_tf else float(tf)
                    val = tf_val * self.idf_[idx]
                    vec[idx] = val
                    norm_sq += val * val
            if norm_sq > 0.0:
                inv_norm = 1.0 / math.sqrt(norm_sq)
                for idx in vec:
                    vec[idx] *= inv_norm
            rows.append(vec)
        return rows


class TfidfNaiveBayes:
    """
    Multinomial Naive Bayes classifier using TF-IDF unigram + bigram features
    with L2 normalization and tunable Laplace smoothing (alpha).
    """

    def __init__(self, alpha=0.5, ngram_range=(1, 2), min_df=2, max_features=12000, prior_balance=None):
        self.alpha = alpha
        self.prior_balance = prior_balance  # e.g. None for empirical, or {"ham": 0.5, "spam": 0.5}
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True
        )
        self.classes = None
        self.log_priors_ = {}
        self.log_likelihoods_ = {}
        self.feature_count_ = {}

    def fit(self, X, y):
        y = np.array([str(lbl).lower().strip() for lbl in y])
        self.classes = np.unique(y)
        self.vectorizer.fit(X)
        sparse_X = self.vectorizer.transform_sparse(X)
        n_features = len(self.vectorizer.vocabulary_)
        n_docs = len(y)

        for cls in self.classes:
            cls_indices = np.where(y == cls)[0]
            if self.prior_balance and cls in self.prior_balance:
                self.log_priors_[cls] = math.log(self.prior_balance[cls])
            else:
                self.log_priors_[cls] = math.log(len(cls_indices) / max(n_docs, 1))

            counts = np.zeros(n_features, dtype=np.float64)
            for i in cls_indices:
                for idx, val in sparse_X[i].items():
                    counts[idx] += val
            self.feature_count_[cls] = counts
            denom = counts.sum() + self.alpha * n_features
            self.log_likelihoods_[cls] = np.log((counts + self.alpha) / denom)
        return self

    def _score_sparse(self, vec):
        log_probs = {}
        for cls in self.classes:
            lp = self.log_priors_[cls]
            ll = self.log_likelihoods_[cls]
            for idx, val in vec.items():
                lp += val * ll[idx]
            log_probs[cls] = float(lp)
        return log_probs

    def predict_proba(self, X):
        sparse_X = self.vectorizer.transform_sparse(X)
        results = []
        for vec in sparse_X:
            log_probs = self._score_sparse(vec)
            max_lp = max(log_probs.values())
            exps = {c: math.exp(p - max_lp) for c, p in log_probs.items()}
            total = sum(exps.values())
            results.append({c: float(exps[c] / total) for c in self.classes})
        return results

    def predict(self, X, spam_threshold=0.5):
        probs_list = self.predict_proba(X)
        preds = []
        for probs in probs_list:
            if "spam" in probs and "ham" in probs:
                preds.append("spam" if probs["spam"] >= spam_threshold else "ham")
            else:
                preds.append(max(probs, key=probs.get))
        return np.array(preds)

    def predict_detailed(self, X, spam_threshold=0.5):
        sparse_X = self.vectorizer.transform_sparse(X)
        terms = self.vectorizer.id_to_term_
        ll_spam = self.log_likelihoods_.get("spam")
        ll_ham = self.log_likelihoods_.get("ham")
        details = []

        for vec in sparse_X:
            log_probs = self._score_sparse(vec)
            max_lp = max(log_probs.values())
            exps = {c: math.exp(p - max_lp) for c, p in log_probs.items()}
            total = sum(exps.values())
            probs = {c: round(float(exps[c] / total), 4) for c in self.classes}

            if "spam" in probs and "ham" in probs:
                best_class = "spam" if probs["spam"] >= spam_threshold else "ham"
            else:
                best_class = max(probs, key=probs.get)
            confidence = round(probs[best_class] * 100, 2)

            influences = []
            if ll_spam is not None and ll_ham is not None:
                for idx, val in vec.items():
                    contrib = float(val * (ll_spam[idx] - ll_ham[idx]))
                    influences.append({
                        "word": terms[idx],
                        "score": round(abs(contrib), 3),
                        "favors": "spam" if contrib > 0 else "ham"
                    })
                influences.sort(key=lambda item: item["score"], reverse=True)

            top_triggers = [it["word"] for it in influences if it["favors"] == best_class][:5]

            details.append({
                "prediction": best_class,
                "confidence": confidence,
                "probabilities": probs,
                "log_probabilities": {c: round(float(p), 2) for c, p in log_probs.items()},
                "trigger_words": top_triggers,
                "word_influences": influences[:8]
            })
        return details


class TfidfLogisticRegression:
    """
    L2-regularized binary Logistic Regression using TF-IDF unigram + bigram
    features. Pure NumPy sparse gradient descent with optional class weighting
    to handle imbalanced datasets cleanly.
    """

    def __init__(
        self,
        learning_rate=2.0,
        n_epochs=250,
        l2_reg=1e-4,
        ngram_range=(1, 2),
        min_df=2,
        max_features=12000,
        spam_weight=1.0,
        ham_weight=1.0,
        spam_threshold=0.55
    ):
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.l2_reg = l2_reg
        self.spam_weight = spam_weight
        self.ham_weight = ham_weight
        self.spam_threshold = spam_threshold
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=True
        )
        self.classes = np.array(["ham", "spam"])
        self.weights_ = None
        self.bias_ = 0.0

    @staticmethod
    def _sigmoid(z):
        if z >= 0:
            ez = math.exp(-min(z, 500.0))
            return 1.0 / (1.0 + ez)
        ez = math.exp(max(z, -500.0))
        return ez / (1.0 + ez)

    def fit(self, X, y):
        y_str = np.array([str(lbl).lower().strip() for lbl in y])
        y_bin = np.array([1.0 if lbl == "spam" else 0.0 for lbl in y_str], dtype=np.float64)
        sample_w = np.where(y_bin == 1.0, self.spam_weight, self.ham_weight)

        self.vectorizer.fit(X)
        sparse_X = self.vectorizer.transform_sparse(X)
        n_features = len(self.vectorizer.vocabulary_)
        n_samples = len(y_bin)
        weight_norm = max(float(sample_w.sum()), 1.0)

        self.weights_ = np.zeros(n_features, dtype=np.float64)
        # Initialize bias to weighted log-odds
        pos_w = float(sample_w[y_bin == 1.0].sum())
        neg_w = float(sample_w[y_bin == 0.0].sum())
        self.bias_ = math.log((pos_w + 1e-6) / (neg_w + 1e-6))

        for _ in range(self.n_epochs):
            grad_w = np.zeros(n_features, dtype=np.float64)
            grad_b = 0.0

            for i in range(n_samples):
                vec = sparse_X[i]
                z = self.bias_
                for idx, val in vec.items():
                    z += self.weights_[idx] * val
                err = (self._sigmoid(z) - y_bin[i]) * sample_w[i]
                grad_b += err
                for idx, val in vec.items():
                    grad_w[idx] += err * val

            grad_w = (grad_w / weight_norm) + self.l2_reg * self.weights_
            grad_b = grad_b / weight_norm

            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b

        return self

    def _score_sparse(self, vec):
        z = self.bias_
        for idx, val in vec.items():
            z += self.weights_[idx] * val
        p_spam = self._sigmoid(z)
        return float(z), float(p_spam)

    def predict_proba(self, X):
        sparse_X = self.vectorizer.transform_sparse(X)
        results = []
        for vec in sparse_X:
            _, p_spam = self._score_sparse(vec)
            results.append({"ham": 1.0 - p_spam, "spam": p_spam})
        return results

    def predict(self, X, spam_threshold=None):
        thresh = self.spam_threshold if spam_threshold is None else spam_threshold
        probs_list = self.predict_proba(X)
        return np.array(["spam" if p["spam"] >= thresh else "ham" for p in probs_list])

    def predict_detailed(self, X, spam_threshold=None):
        thresh = self.spam_threshold if spam_threshold is None else spam_threshold
        sparse_X = self.vectorizer.transform_sparse(X)
        terms = self.vectorizer.id_to_term_
        details = []

        for vec in sparse_X:
            z, p_spam = self._score_sparse(vec)
            p_ham = 1.0 - p_spam
            probs = {"ham": round(p_ham, 4), "spam": round(p_spam, 4)}
            best_class = "spam" if p_spam >= thresh else "ham"
            confidence = round((p_spam if best_class == "spam" else p_ham) * 100, 2)

            influences = []
            for idx, val in vec.items():
                contrib = float(self.weights_[idx] * val)
                influences.append({
                    "word": terms[idx],
                    "score": round(abs(contrib), 3),
                    "favors": "spam" if contrib > 0 else "ham"
                })
            influences.sort(key=lambda item: item["score"], reverse=True)
            top_triggers = [it["word"] for it in influences if it["favors"] == best_class][:5]

            details.append({
                "prediction": best_class,
                "confidence": confidence,
                "probabilities": probs,
                "log_probabilities": {
                    "ham": round(math.log(max(p_ham, 1e-12)), 2),
                    "spam": round(math.log(max(p_spam, 1e-12)), 2)
                },
                "trigger_words": top_triggers,
                "word_influences": influences[:8]
            })
        return details


class NaiveBayes:
    """Original baseline Multinomial Naive Bayes (kept for comparison & backward compatibility)."""

    def __init__(self):
        self.classes = None
        self.word_counts = {}
        self.class_counts = {}
        self.total_words = {}
        self.vocabulary = set()

    def _tokenize(self, text):
        return re.findall(r'\b[a-z0-9]{2,}\b', str(text).lower())

    def fit(self, X, y):
        self.classes = np.unique(y)
        for class_name in self.classes:
            class_messages = X[y == class_name]
            self.class_counts[class_name] = len(class_messages)
            self.word_counts[class_name] = {}
            for message in class_messages:
                for word in self._tokenize(message):
                    self.vocabulary.add(word)
                    self.word_counts[class_name][word] = self.word_counts[class_name].get(word, 0) + 1
            self.total_words[class_name] = sum(self.word_counts[class_name].values())

    def predict(self, X):
        predictions = []
        total_messages = sum(self.class_counts.values())
        vocabulary_size = len(self.vocabulary)
        for message in X:
            words = self._tokenize(message)
            best_class = None
            best_probability = -float("inf")
            for class_name in self.classes:
                probability = np.log(self.class_counts[class_name] / total_messages)
                total_words = self.total_words.get(class_name, sum(self.word_counts[class_name].values()))
                for word in words:
                    if word in self.vocabulary:
                        word_count = self.word_counts[class_name].get(word, 0)
                        probability += np.log((word_count + 1) / (total_words + vocabulary_size))
                if probability > best_probability:
                    best_probability = probability
                    best_class = class_name
            predictions.append(best_class)
        return np.array(predictions)

    def predict_proba(self, X):
        total_messages = sum(self.class_counts.values())
        vocabulary_size = len(self.vocabulary)
        results = []
        for message in X:
            words = self._tokenize(message)
            log_probs = {}
            for class_name in self.classes:
                log_p = np.log(self.class_counts[class_name] / total_messages)
                total_words = self.total_words.get(class_name, sum(self.word_counts[class_name].values()))
                for word in words:
                    if word in self.vocabulary:
                        word_count = self.word_counts[class_name].get(word, 0)
                        log_p += np.log((word_count + 1) / (total_words + vocabulary_size))
                log_probs[class_name] = log_p
            max_log = max(log_probs.values())
            exp_probs = {c: np.exp(p - max_log) for c, p in log_probs.items()}
            sum_exp = sum(exp_probs.values())
            results.append({c: float(exp_probs[c] / sum_exp) for c in self.classes})
        return results

    def predict_detailed(self, X):
        total_messages = sum(self.class_counts.values())
        vocabulary_size = len(self.vocabulary)
        details = []
        spam_class = "spam" if "spam" in self.classes else self.classes[-1]
        ham_class = "ham" if "ham" in self.classes else self.classes[0]
        spam_total = self.total_words.get(spam_class, sum(self.word_counts.get(spam_class, {}).values()))
        ham_total = self.total_words.get(ham_class, sum(self.word_counts.get(ham_class, {}).values()))

        for message in X:
            words = self._tokenize(message)
            log_probs = {}
            word_influences = []
            for class_name in self.classes:
                log_p = np.log(self.class_counts[class_name] / total_messages)
                total_words = self.total_words.get(class_name, sum(self.word_counts[class_name].values()))
                for word in words:
                    if word in self.vocabulary:
                        word_count = self.word_counts[class_name].get(word, 0)
                        log_p += np.log((word_count + 1) / (total_words + vocabulary_size))
                log_probs[class_name] = log_p

            seen = set()
            for word in words:
                if word in self.vocabulary and word not in seen:
                    seen.add(word)
                    p_spam = (self.word_counts.get(spam_class, {}).get(word, 0) + 1) / (spam_total + vocabulary_size)
                    p_ham = (self.word_counts.get(ham_class, {}).get(word, 0) + 1) / (ham_total + vocabulary_size)
                    llr = float(np.log(p_spam) - np.log(p_ham))
                    word_influences.append({
                        "word": word,
                        "score": round(abs(llr), 3),
                        "favors": "spam" if llr > 0 else "ham"
                    })
            word_influences.sort(key=lambda item: item["score"], reverse=True)
            max_log = max(log_probs.values())
            exp_probs = {c: np.exp(p - max_log) for c, p in log_probs.items()}
            sum_exp = sum(exp_probs.values())
            probs = {c: round(float(exp_probs[c] / sum_exp), 4) for c in self.classes}
            best_class = max(probs, key=probs.get)
            details.append({
                "prediction": best_class,
                "confidence": round(probs[best_class] * 100, 2),
                "probabilities": probs,
                "log_probabilities": {c: round(float(p), 2) for c, p in log_probs.items()},
                "trigger_words": [it["word"] for it in word_influences if it["favors"] == best_class][:5],
                "word_influences": word_influences[:8]
            })
        return details
