"""
Contextual classical baselines (Part 1, Sections 2.1 and 3.4).

* Multinomial naive Bayes on word counts, smoothing alpha in {0.1, 1, 10}
* Logistic regression on TF-IDF,  inverse regularisation C in {0.1, 1, 10}
each crossed with unigram or unigram+bigram features -> 6 configurations per model and data size.
Vectorisers are fitted on the training subset only. Selection uses development macro-F1; the selected
configuration is then evaluated once on the held-out split.
"""
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402

from dora_anchor.data import build_splits  # noqa: E402
from dora_anchor.metrics import classification_metrics  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def make(model, ngram, hp):
    if model == "naive_bayes":
        return CountVectorizer(ngram_range=ngram), MultinomialNB(alpha=hp)
    return TfidfVectorizer(ngram_range=ngram, sublinear_tf=True), LogisticRegression(C=hp, max_iter=2000)


def main():
    splits = build_splits()
    out = []
    for size, train in splits.subsets.items():
        for model in ("naive_bayes", "logistic_regression"):
            trials = []
            for ngram, hp in itertools.product([(1, 1), (1, 2)], [0.1, 1.0, 10.0]):
                vec, clf = make(model, ngram, hp)
                X = vec.fit_transform(train.sentence)          # fitted on training data only
                clf.fit(X, train.label)
                p_dev = clf.predict_proba(vec.transform(splits.dev.sentence))[:, 1]
                trials.append({"ngram": ngram, "hp": hp, "dev": classification_metrics(splits.dev.label, p_dev),
                               "vec": vec, "clf": clf})
            # ties -> first in grid order (unigrams, smaller hp)
            best = max(trials, key=lambda t: t["dev"]["macro_f1"])
            p_ho = best["clf"].predict_proba(best["vec"].transform(splits.heldout.sentence))[:, 1]
            rec = {"method": model, "size": size, "ngram": list(best["ngram"]), "hp": best["hp"],
                   "dev": best["dev"], "heldout": classification_metrics(splits.heldout.label, p_ho),
                   "heldout_probs": [round(float(x), 5) for x in p_ho],
                   "all_trials_dev_f1": [{"ngram": list(t["ngram"]), "hp": t["hp"], "dev_f1": t["dev"]["macro_f1"]}
                                         for t in trials]}
            out.append(rec)
            print(f"{model:20s} n={size:5d} best ngram={best['ngram']} hp={best['hp']:<5} "
                  f"dev F1={best['dev']['macro_f1']:.4f} held-out F1={rec['heldout']['macro_f1']:.4f}")
    with open(os.path.join(RESULTS, "classical.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
