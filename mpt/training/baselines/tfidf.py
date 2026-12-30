"""TF-IDF baselines for Stage 2."""
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


class TfidfBaseline:
    """TF-IDF with logistic regression ("lr") or linear SVM ("svm")."""

    def __init__(self, kind: str, C: float = 1.0, seed: int = 42):
        self.kind, self.C, self.seed = kind, C, seed
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)

    def _fit_one(self, X, y):
        """Fit one binary model."""
        if len(set(y)) < 2:  # label always or never present
            return 10.0 if y[0] else -10.0
        model = (LogisticRegression(C=self.C, class_weight="balanced", max_iter=1000)
                 if self.kind == "lr" else
                 LinearSVC(C=self.C, class_weight="balanced", random_state=self.seed))
        return model.fit(X, y)

    def fit(self, texts: list[str], y: dict) -> "TfidfBaseline":
        """Fit one model per label."""
        X = self.tfidf.fit_transform(texts)
        cols = {"agenda": y["agenda"], "sub": y["sub"], "category": y["category"][:, None]}
        self.models = {h: [self._fit_one(X, c) for c in t.numpy().astype(int).T]
                       for h, t in cols.items()}
        return self

    def logits(self, texts: list[str]) -> dict:
        """Scores in the same format as AgendaClassifier."""
        X = self.tfidf.transform(texts)
        out = {}
        for h, models in self.models.items():
            s = np.zeros((len(texts), len(models)), dtype=np.float32)
            for k, m in enumerate(models):
                s[:, k] = m if isinstance(m, float) else m.decision_function(X)
            out[h] = torch.from_numpy(s)
        out["category"] = torch.cat([-out["category"], out["category"]], dim=1)
        return out


def full_text(doc) -> str:
    """All block text joined."""
    return " ".join(b.text for b in doc.blocks)
