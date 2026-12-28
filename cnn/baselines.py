"""Classical pixel classifiers used in the original experiment."""

import numpy as np
from skimage.feature import hessian_matrix, hessian_matrix_eigvals, local_binary_pattern
from skimage.filters import gaussian
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier

SCALES = (3, 6, 12)


def features(img):
    """39 признаков на пиксель: |собств. числа Гессе|, плотности 10 LBP-паттернов,
    локальная дисперсия — каждое размыто гауссом на 3 масштабах."""
    f = img.astype(np.float32) / 255
    hme = hessian_matrix_eigvals(hessian_matrix(f, sigma=1, use_gaussian_derivatives=False))
    lbp = local_binary_pattern(img, 8, 1, "uniform")
    lbp_onehot = [(lbp == k).astype(np.float32) for k in range(10)]
    sq = f**2
    feats = []
    for r in SCALES:
        feats += [gaussian(np.abs(h), r) for h in hme]
        feats += [gaussian(p, r) for p in lbp_onehot]
        m = gaussian(f, r)
        feats.append(gaussian(sq, r) - m**2)
    return np.stack(feats, -1).reshape(-1, len(feats))


def kmeans_baseline(img, r=5):
    """Два кластера по сглаженным собственным значениям Гессиана."""
    hme = hessian_matrix_eigvals(hessian_matrix(img, sigma=10e-3, use_gaussian_derivatives=False))
    X = np.moveaxis(gaussian(hme, sigma=(0, r, r)), 0, -1).reshape(-1, 2)
    y = KMeans(2, random_state=1, n_init=3).fit(X).labels_
    return 1 - y if (y == 1).sum() > (y == 0).sum() else y


def fit_boosting(pairs, pixels=1000, iterations=50):
    """Limit the number of pixels per image so the example runs on a laptop."""
    rng = np.random.default_rng(1)
    xs, ys = [], []
    for image, mask in pairs:
        idx = rng.choice(image.size, min(pixels, image.size), replace=False)
        xs.append(features(image)[idx])
        ys.append(mask.ravel()[idx])
    clf = HistGradientBoostingClassifier(max_iter=iterations, learning_rate=0.1, random_state=0)
    return clf.fit(np.concatenate(xs), np.concatenate(ys))
