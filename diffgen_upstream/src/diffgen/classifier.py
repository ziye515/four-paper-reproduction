"""RF distribution classifier with the nine feature families in section 2.2.

The paper does not specify feature-vector dimensions, the distribution list,
synthetic parameter ranges, or the number of training examples. These choices
are fully recorded in configs/paper.json and docs/protocol.md.
"""
import argparse
import time
import warnings

import joblib
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

from .common import ROOT, config, save_json


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError('nonfinite input')
    std = x.std()
    return (x - x.mean()) / (std if std > 0 else 1.)


def features(x):
    x = normalize(x)
    # Nine families: mean, variance, skewness, kurtosis, quantiles, MAD,
    # histogram, Shannon entropy, Fourier magnitudes. All fixed length.
    hist, _ = np.histogram(x, bins=np.linspace(-5, 5, 33))
    hist = hist / len(x)
    counts = np.r_[np.mean(x < -5), hist, np.mean(x > 5)]
    spec = np.abs(np.fft.rfft(x)) / len(x)
    # Fixed frequency band energies avoid depending on trace length.
    fft_bands = [np.sqrt(np.sum(b * b)) for b in np.array_split(spec[1:], 16)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        moments = [x.mean(), x.var(), stats.skew(x), stats.kurtosis(x)]
    vector = np.r_[moments, np.quantile(x, np.linspace(0, 1, 21)),
                   stats.median_abs_deviation(x), counts,
                   stats.entropy(counts + 1e-15), fft_bands]
    return np.nan_to_num(vector, nan=0., posinf=1e6, neginf=-1e6)


def draw_distribution(name, rng, n):
    # Location and scale disappear under the paper's per-field Z-score step.
    positive = lambda: float(rng.uniform(0.5, 6.0))
    shape = {
        'gamma': lambda: (positive(),), 'beta': lambda: (positive(), positive()),
        'lognorm': lambda: (float(rng.uniform(.2, 1.5)),),
        'weibull_min': lambda: (positive(),), 'weibull_max': lambda: (positive(),),
        'chi2': lambda: (float(rng.uniform(1, 20)),),
        't': lambda: (float(rng.uniform(1.5, 20)),),
        'f': lambda: (float(rng.uniform(1, 15)), float(rng.uniform(3, 20))),
        'pareto': lambda: (float(rng.uniform(1, 6)),), 'powerlaw': lambda: (positive(),),
        'triang': lambda: (float(rng.uniform(.05, .95)),),
        'loggamma': lambda: (positive(),), 'invgauss': lambda: (positive(),),
        'invgamma': lambda: (positive(),), 'burr12': lambda: (positive(), positive()),
        'genextreme': lambda: (float(rng.uniform(-.4, .4)),),
        'gennorm': lambda: (positive(),), 'exponnorm': lambda: (positive(),),
        'dweibull': lambda: (positive(),),
    }
    args = shape[name]() if name in shape else ()
    return getattr(stats, name).rvs(*args, size=n, random_state=rng)


def train_classifier(cfg, out):
    cc = cfg['classifier']
    rng = np.random.default_rng(cfg['seed'])
    x, y, samples = [], [], []
    for name in cc['distributions']:
        for _ in range(cc['samples_per_distribution']):
            s = draw_distribution(name, rng, cc['sample_length'])
            x.append(features(s))
            y.append(name)
            samples.append(normalize(s).astype('float32'))
        print('classifier corpus:', name, len(x), flush=True)
    x, y = np.array(x), np.array(y)
    train, test = train_test_split(np.arange(len(x)), train_size=cc['train_fraction'],
                                  stratify=y, random_state=cfg['seed'])
    # Same frozen split for all five classifiers; noise only in the test set.
    tests = {'clean': x[test]}
    for kind in ['uniform', 'exponential']:
        noisy = []
        for i in test:
            s = samples[i].astype('float64')
            if kind == 'uniform':
                noise = rng.uniform(-np.sqrt(3), np.sqrt(3), len(s))
            else:
                noise = rng.exponential(1., len(s)) - 1.
            noisy.append(features(s + cc['noise_std_ratio'] * noise))
        tests[kind] = np.array(noisy)
    models = {
        'RF': RandomForestClassifier(n_estimators=cc['trees'], n_jobs=4, random_state=cfg['seed']),
        'DT': DecisionTreeClassifier(random_state=cfg['seed']),
        'SVM': make_pipeline(StandardScaler(), SVC()),
        'KNN': make_pipeline(StandardScaler(), KNeighborsClassifier()),
        'NB': make_pipeline(StandardScaler(), GaussianNB()),
    }
    results = {}
    out.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(x[train], y[train])
        result = {'train_seconds': time.perf_counter() - start}
        for kind, xt in tests.items():
            yp = model.predict(xt)
            result[kind + '_accuracy'] = accuracy_score(y[test], yp)
            if kind == 'clean':
                result['confusion_matrix'] = confusion_matrix(y[test], yp, labels=cc['distributions']).tolist()
        results[name] = result
        if name == 'RF':
            joblib.dump(model, out / 'rf.joblib')
        print(name, {k: v for k, v in result.items() if k != 'confusion_matrix'}, flush=True)
    np.savez_compressed(out / 'corpus_features.npz', x=x, y=y, train=train, test=test)
    save_json(out / 'classifier_metrics.json', {'config': cfg, 'train_cases': len(train), 'test_cases': len(test), 'results': results})


def classify(x, model, theta=.9, tau=.01):
    probabilities = model.predict_proba(features(x)[None])[0]
    index = int(np.argmax(probabilities))
    probability = float(probabilities[index])
    unique_ratio = len(np.unique(x)) / len(x)
    route = 'statistical' if probability > theta else ('categorical' if unique_ratio < tau else 'continuous')
    return {'route': route, 'distribution': str(model.classes_[index]),
            'probability': probability, 'unique_ratio': unique_ratio,
            'theta': theta, 'tau': tau,
            'top5': sorted(zip(model.classes_.tolist(), probabilities.tolist()), key=lambda t: -t[1])[:5]}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config')
    a = p.parse_args()
    train_classifier(config(a.config), ROOT / 'results/classifier')
