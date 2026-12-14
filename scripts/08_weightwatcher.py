"""Ağırlık spektrumu analizi (WeightWatcher): GPU gerekmez.

Her katmanın ağırlık matrisinin özdeğer dağılımına güç yasası uydurur ve α üssünü verir
(α ≈ 2–6 iyi eğitilmiş, büyük α az eğitilmiş). Veri gerektirmez.

  pip install weightwatcher
  python scripts/08_weightwatcher.py --model Qwen/Qwen3-VL-2B-Thinking --out runs/ww
"""
import argparse
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
ap.add_argument("--out", default="runs/ww")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

import torch  # noqa: E402
import weightwatcher as ww  # noqa: E402
import transformers  # noqa: E402

model = None
for cls in ("AutoModelForImageTextToText", "Qwen3VLForConditionalGeneration"):
    if hasattr(transformers, cls):
        try:
            model = getattr(transformers, cls).from_pretrained(
                args.model, torch_dtype=torch.float32, low_cpu_mem_usage=True)
            break
        except Exception as e:  # sınıf bu modeli tanımıyorsa sıradakini dene
            print(f"{cls}: {e}")
if model is None:
    raise SystemExit("Model yüklenemedi")
model.eval()

# Yalnızca dil modelinin 28 katmanı: dev gömme matrisi (151k x 2048) ve görüntü kodlayıcı dışarıda,
# yoksa CPU'da çok uzun sürer.
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tvlm.vlm import _language_model  # noqa: E402
layers = _language_model(model).layers
print(f"{len(layers)} katman analiz ediliyor...", flush=True)
details = ww.WeightWatcher(model=layers).analyze()
details.to_csv(out / "ww_details.csv", index=False)

name_col = "longname" if "longname" in details.columns else "name"
def decoder_layer(n: str):
    m = re.match(r"(?:layers\.)?(\d+)\.", str(n))
    return int(m.group(1)) if m else None

details["decoder_layer"] = details[name_col].map(decoder_layer)
lm = details.dropna(subset=["decoder_layer", "alpha"])
per_layer = lm.groupby("decoder_layer")["alpha"].agg(["mean", "min", "max", "count"])
per_layer.to_csv(out / "ww_alpha_per_layer.csv")
print(per_layer.to_string())

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(lm["decoder_layer"], lm["alpha"], s=12, alpha=0.5, label="tek matris")
ax.plot(per_layer.index, per_layer["mean"], color="#FF6B35", marker="o", label="katman ortalaması")
ax.axhspan(2, 6, color="#4C7DFF", alpha=0.1, label="α 2–6 (iyi eğitilmiş)")
ax.set_xlabel("dil modeli katmanı")
ax.set_ylabel("α (güç yasası üssü)")
ax.set_title(f"WeightWatcher: {args.model}")
ax.legend(fontsize=8)
fig.savefig(out / "07_weightwatcher_alpha.png", dpi=150, bbox_inches="tight")
print(f"Çıktılar: {out.resolve()}")
