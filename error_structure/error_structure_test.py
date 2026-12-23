#!/usr/bin/env python3
"""
***This file is AI-generated.***

Error-structure kill test on CIFAR-10N (real human label noise).

For each CIFAR-10 class (one-vs-rest), at several prevalences and training-set sizes, train a
linear probe on frozen ResNet-50 embeddings three ways:
  clean           - true labels
  human           - real human labels from CIFAR-10N
  random_matched  - random flips with EXACTLY the same number of false negatives and
                    false positives as the human labels in that sample
Score each probe by AUC on the clean CIFAR-10 test set.

Prediction being tested: human errors are LESS harmful than matched random errors when
positives are scarce (few positives per feature dimension), and that advantage shrinks or
flips when positives are plentiful.

Usage:
  python error_structure_test.py            # full run
  python error_structure_test.py --quick    # ~2-minute smoke test
  python error_structure_test.py --fast     # CPU-only machine: smaller, faster embedding model
Outputs (in --out, default results/ next to this script): results_raw.csv, summary.csv, crossover.png
"""
import argparse, io, os, pickle, sys, time, urllib.request, zipfile
import numpy as np

LABELS_URL = "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/main/data/CIFAR-10_human.pt"
HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


# ---------------------------------------------------------------- CIFAR-10N labels
def load_cifar10n(path):
    """Read CIFAR-10_human.pt without executing arbitrary pickled code (numpy arrays only)."""
    allowed = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
               ("numpy._core.multiarray", "scalar"), ("collections", "OrderedDict"), ("_codecs", "encode")}

    class Safe(pickle.Unpickler):
        def find_class(self, mod, name):
            if (mod, name) in allowed:
                return super().find_class(mod, name)
            raise pickle.UnpicklingError(f"unexpected object in label file: {mod}.{name}")

    with zipfile.ZipFile(path) as z:
        pkl = [n for n in z.namelist() if n.endswith("data.pkl")][0]
        d = Safe(io.BytesIO(z.read(pkl))).load()
    return {k: np.asarray(v) for k, v in d.items()}


# ---------------------------------------------------------------- embeddings
def get_embeddings(data_dir, cache, batch_size, workers, fast=False):
    if os.path.exists(cache):
        z = np.load(cache)
        print(f"[embeddings] loaded cache {cache}")
        return z["Xtr"], z["ytr"], z["Xte"], z["yte"]
    import torch, torchvision
    from torch.utils.data import DataLoader
    if torch.cuda.is_available():
        device = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = "mps"                                   # Apple-silicon Mac GPU
    else:
        device = "cpu"
        torch.set_num_threads(os.cpu_count() or 1)
    print(f"[embeddings] device = {device}, model = {'resnet18 @112px (fast)' if fast else 'resnet50 @224px'}")
    if fast:
        from torchvision import transforms
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        model = torchvision.models.resnet18(weights=weights)
        tf = transforms.Compose([transforms.Resize(112), transforms.ToTensor(),
                                 transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    else:
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        model = torchvision.models.resnet50(weights=weights)
        tf = weights.transforms()
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    out = []
    for train in (True, False):
        ds = torchvision.datasets.CIFAR10(data_dir, train=train, download=True, transform=tf)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=(device == "cuda"))
        feats, t0 = [], time.time()
        with torch.no_grad():
            for i, (x, _) in enumerate(dl):
                x = x.to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", enabled=(device == "cuda")):
                    f = model(x)
                feats.append(f.float().cpu().numpy())
                if i % 20 == 0:
                    print(f"  {'train' if train else 'test'} batch {i+1}/{len(dl)}  ({time.time()-t0:.0f}s)", flush=True)
        out += [np.concatenate(feats), np.asarray(ds.targets)]
    Xtr, ytr, Xte, yte = out
    np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    print(f"[embeddings] saved {cache}  train {Xtr.shape}  test {Xte.shape}")
    return Xtr, ytr, Xte, yte


def fake_embeddings(ytr, seed=0, d=64):
    """Synthetic stand-in features (only for testing the pipeline without images)."""
    r = np.random.default_rng(seed)
    means = 0.6 * r.standard_normal((10, d))
    yte = np.repeat(np.arange(10), 1000)
    return (r.standard_normal((50000, d)) + means[ytr], ytr, r.standard_normal((10000, d)) + means[yte], yte)


# ---------------------------------------------------------------- one experiment cell
def run_cell(cell, Ztr, clean, noisy_sets, Zte, yte_all, Cs):
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    warnings.filterwarnings("ignore")
    k, noise, pi, n, seed = cell
    rng = np.random.default_rng([k, int(pi * 1000), n, seed, len(noise)])
    pos, neg = np.where(clean == k)[0], np.where(clean != k)[0]
    n_pos = int(round(pi * n)); n_neg = n - n_pos
    if n_pos < 10 or n_pos > len(pos) or n_neg > len(neg):
        return []
    idx = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    X = Ztr[idx]
    y = clean[idx] == k
    yh = noisy_sets[noise][idx] == k
    fn_count, fp_count = int((y & ~yh).sum()), int((~y & yh).sum())
    yr = y.copy()                                   # random flips, exactly matched counts
    yr[rng.choice(np.where(y)[0], fn_count, replace=False)] = False
    yr[rng.choice(np.where(~y)[0], fp_count, replace=False)] = True
    ytest = yte_all == k
    rows = []
    for name, lab in (("clean", y), ("human", yh), ("random_matched", yr)):
        if lab.sum() < 4 or (~lab).sum() < 4:
            continue
        # tune C on a held-out split using the SAME (possibly noisy) labels, as a practitioner would
        Xa, Xb, la, lb = train_test_split(X, lab, test_size=0.25, stratify=lab, random_state=seed)
        best_C, best_v = Cs[0], -1
        for C in Cs:
            m = LogisticRegression(C=C, max_iter=3000).fit(Xa, la)
            v = roc_auc_score(lb, Xb @ m.coef_[0])
            if v > best_v:
                best_C, best_v = C, v
        m = LogisticRegression(C=best_C, max_iter=3000).fit(X, lab)
        rows.append(dict(cls=CLASSES[k], noise=noise, prevalence=pi, n_train=n, seed=seed, labels=name,
                         auc=roc_auc_score(ytest, Zte @ m.coef_[0]), C=best_C,
                         n_pos=n_pos, false_neg=fn_count, false_pos=fp_count))
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data"), help="where CIFAR-10 and the CIFAR-10N labels are stored")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--dim", type=int, default=256, help="PCA dimension of the probe features")
    ap.add_argument("--prevalences", default="0.02,0.05,0.2,0.5")
    ap.add_argument("--sizes", default="2000,10000")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=-1, help="parallel CPU workers for the probes (-1 = all cores)")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4, help="image-loading workers for the embedding step")
    ap.add_argument("--quick", action="store_true", help="small smoke test: 3 classes, 1 seed")
    ap.add_argument("--fast", action="store_true", help="smaller/faster embedding model for CPU-only machines (resnet18 @112px)")
    ap.add_argument("--fake-embeddings", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    os.makedirs(a.data, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    import pandas as pd
    from joblib import Parallel, delayed
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    # 1) labels
    lab_path = os.path.join(a.data, "CIFAR-10_human.pt")
    if not os.path.exists(lab_path):
        print(f"[labels] downloading {LABELS_URL}")
        urllib.request.urlretrieve(LABELS_URL, lab_path)
    L = load_cifar10n(lab_path)
    clean = L["clean_label"]
    noisy_sets = {"aggre (9% error)": L["aggre_label"], "worse (40% error)": L["worse_label"]}

    # 2) embeddings
    if a.fake_embeddings:
        Xtr, ytr, Xte, yte = fake_embeddings(clean)
    else:
        cache = os.path.join(a.data, "resnet18_112_embeddings.npz" if a.fast else "resnet50_embeddings.npz")
        Xtr, ytr, Xte, yte = get_embeddings(a.data, cache, a.batch, a.workers, fast=a.fast)
    if not a.fake_embeddings:
        assert (ytr == clean).all(), "CIFAR-10N clean labels do not line up with the CIFAR-10 training order"

    # 3) PCA + standardize (unsupervised, fit on training images)
    d = min(a.dim, Xtr.shape[1])
    pca = PCA(n_components=d, random_state=0).fit(Xtr)
    sc = StandardScaler().fit(pca.transform(Xtr))
    Ztr, Zte = sc.transform(pca.transform(Xtr)), sc.transform(pca.transform(Xte))
    print(f"[features] probe dimension d = {d}")

    # 4) experiment grid
    classes = range(3) if a.quick else range(10)
    seeds = 1 if a.quick else a.seeds
    prevs = [float(x) for x in a.prevalences.split(",")]
    sizes = [int(x) for x in a.sizes.split(",")]
    cells = [(k, nz, pi, n, s) for k in classes for nz in noisy_sets for pi in prevs for n in sizes for s in range(seeds)]
    print(f"[probes] {len(cells)} cells x 3 label types ...", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs, verbose=5)(
        delayed(run_cell)(c, Ztr, clean, noisy_sets, Zte, yte, [0.01, 0.1, 1.0]) for c in cells)
    df = pd.DataFrame([r for rows in res for r in rows])
    df.to_csv(os.path.join(a.out, "results_raw.csv"), index=False)
    print(f"[probes] done in {time.time()-t0:.0f}s")

    # 5) summary: per class average over seeds, then mean and 95% CI across classes
    wide = df.pivot_table(index=["noise", "n_train", "prevalence", "cls", "seed"], columns="labels", values="auc").reset_index()
    wide["delta"] = wide["human"] - wide["random_matched"]
    per_cls = wide.groupby(["noise", "n_train", "prevalence", "cls"])[["clean", "human", "random_matched", "delta"]].mean().reset_index()
    from scipy import stats
    out = []
    for (nz, n, pi), g in per_cls.groupby(["noise", "n_train", "prevalence"]):
        m, se = g["delta"].mean(), g["delta"].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
        tcrit = stats.t.ppf(0.975, len(g) - 1) if len(g) > 1 else np.nan
        out.append(dict(noise=nz, n_train=n, prevalence=pi, positives_per_dim=round(pi * n / d, 2),
                        auc_clean=g["clean"].mean(), auc_human=g["human"].mean(), auc_random_matched=g["random_matched"].mean(),
                        delta_human_minus_random=m, ci_low=m - tcrit * se, ci_high=m + tcrit * se, n_classes=len(g)))
    S = pd.DataFrame(out).sort_values(["noise", "positives_per_dim"])
    S.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\n================ SUMMARY (AUC on clean test labels) ================")
    print(S.round(3).to_string(index=False))

    # 6) pre-registered verdict
    print("\n================ VERDICT ================")
    for nz, g in S.groupby("noise"):
        low, high = g[g.positives_per_dim <= 1], g[g.positives_per_dim >= 5]
        if len(low) == 0 or len(high) == 0:
            print(f"{nz}: not enough cells in both regimes to judge"); continue
        dl, dh = low.delta_human_minus_random.mean(), high.delta_human_minus_random.mean()
        low_sig = (low.ci_low > 0).all()
        ok = dl >= 0.01 and low_sig and (dh <= dl - 0.01)
        print(f"{nz}: scarce positives delta = {dl:+.3f} (CI above 0 in all scarce cells: {low_sig}); "
              f"plentiful positives delta = {dh:+.3f}  ->  {'PASS' if ok else 'FAIL'}")
    print("PASS = human errors hurt less than matched random errors when positives are scarce, "
          "and that advantage shrinks by >= 0.01 AUC when positives are plentiful.")

    # 7) plot
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for nz, g in S.groupby("noise"):
            ax.errorbar(g.positives_per_dim, g.delta_human_minus_random,
                        yerr=[g.delta_human_minus_random - g.ci_low, g.ci_high - g.delta_human_minus_random],
                        fmt="o-", capsize=3, label=nz)
        ax.axhline(0, color="gray", lw=1)
        ax.set_xscale("log"); ax.set_xlabel("positives per feature dimension (log scale)")
        ax.set_ylabel("AUC(human) - AUC(matched random)")
        ax.set_title("Are real human errors less harmful than random ones?")
        ax.legend(); fig.tight_layout()
        fig.savefig(os.path.join(a.out, "crossover.png"), dpi=150)
        print(f"\n[plot] saved {os.path.join(a.out, 'crossover.png')}")
    except Exception as e:
        print(f"[plot] skipped ({e})")


if __name__ == "__main__":
    main()
