"""Kıyas çizgisi: ağırlığa dokunmadan yalnız karar eşiğini ayarlamak.

Soru: Model drone'lu/drone'suz kırpmaları içeride ayırıyor (AUROC yüksek) ama eşik 0'da
"hayır"a kaymış. Eşiği doğrulama kümesinde seçip test kümesine bir kez uygularsak ne olur?
Her ağırlık düzeltmesi (10_, 11_) bu kıyas çizgisini geçmeli.

Girdi: 10_agirlik_duzenleme.py'nin per_image.csv dosyaları (val ve test).
Eşik: val'de denge doğruluğunu en yükselten aday (sıralı Δ'ların orta noktaları).
Aralık: test kümesinde sınıf içi bootstrap (varsayılan 2000) ile denge doğruluğunun %95 aralığı.

Kullanım:
  python scripts/12_esik_kiyas.py --val runs/agirlik_val/per_image.csv \
      --test runs/agirlik_test/per_image.csv --condition base --out runs/esik_kiyas.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--val", required=True)
ap.add_argument("--test", required=True)
ap.add_argument("--condition", default="base")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
args = ap.parse_args()


def split(df):
    d = df[df.condition == args.condition]
    if d.empty:
        raise SystemExit(f"koşul yok: {args.condition}")
    return d[d.label == 1].delta.to_numpy(float), d[d.label == 0].delta.to_numpy(float)


def rates(pos, neg, thr):
    return float((pos > thr).mean()), float((neg <= thr).mean())


vp, vn = split(pd.read_csv(args.val))
tp, tn = split(pd.read_csv(args.test))

c = np.unique(np.concatenate([vp, vn]))
cands = np.concatenate([[0.0], (c[:-1] + c[1:]) / 2])
thr = float(max(cands, key=lambda x: sum(rates(vp, vn, x))))

rng = np.random.default_rng(args.seed)
bs = [(np.mean(rng.choice(tp, len(tp)) > thr) + np.mean(rng.choice(tn, len(tn)) <= thr)) / 2
      for _ in range(args.boot)]
out = {"condition": args.condition, "threshold_from_val": thr}
for name, pos, neg in (("val", vp, vn), ("test", tp, tn)):
    for t, tag in ((0.0, "thr0"), (thr, "thr_val")):
        tpr, tnr = rates(pos, neg, t)
        out[f"{name}_{tag}"] = {"tpr": tpr, "tnr": tnr, "bal_acc": (tpr + tnr) / 2, "n_pos": len(pos), "n_neg": len(neg)}
out["test_thr_val_bal_ci95"] = [float(x) for x in np.percentile(bs, [2.5, 97.5])]

print(f"eşik (val'de seçildi): {thr:+.3f}")
for k in ("val_thr0", "val_thr_val", "test_thr0", "test_thr_val"):
    m = out[k]
    print(f"  {k:13s} TPR {m['tpr']:.3f}  TNR {m['tnr']:.3f}  denge {m['bal_acc']:.3f}")
lo, hi = out["test_thr_val_bal_ci95"]
print(f"  test denge %95: [{lo:.3f}, {hi:.3f}]  (örneklem içi değil: eşik val'den)")
if args.out:
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
