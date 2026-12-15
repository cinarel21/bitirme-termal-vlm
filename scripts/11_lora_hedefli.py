"""Hedefli LoRA: yalnızca seçilen katmanlara küçük eğitilebilir ekler (adaptör) koyup
modelin kendi YES/NO kararını termal kırpmalarla düzeltmek.

Neden: WeightWatcher 17–23. katmanları "zayıf eğitilmiş" (α > 6) gösteriyor ve karar tam bu
katmanlarda YES'ten NO'ya dönüyor. Ağır kuyruklu öz-düzenlileştirme (HT-SR) literatüründe
zayıf eğitilmiş katmanlara daha fazla eğitim kapasitesi vermek önerilir:
  * TempBalance (NeurIPS 2023, arXiv 2312.00359): katman başına öğrenme oranı α'ya göre.
  * Model Balancing (EMNLP 2024, arXiv 2410.12178): az veride ince ayar, kazanç veri azaldıkça artıyor.
  * AlphaLoRA (EMNLP 2024, arXiv 2410.10054): LoRA uzmanlarını katman kalitesine göre dağıtıyor.
Burada en sade sınama: aynı parametre bütçesiyle LoRA'yı 17–23'e mi, kontrol katmanlarına
(8–14) mı koymak daha iyi? Eğitim kaybı: B=0 karar konumunda [logit YES, logit NO] üzerinde
iki sınıflı çapraz entropi (modelin kendi cevap tokenları; yeni sınıflandırıcı başlığı yok).

  python scripts/11_lora_hedefli.py --manifest crops/manifest_ir.csv --layers 17-23 \
      --steps 300 --out runs/lora_17_23
  python scripts/11_lora_hedefli.py --manifest crops/manifest_ir.csv --layers 8-14 \
      --steps 300 --out runs/lora_8_14
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
ap.add_argument("--manifest", required=True)
ap.add_argument("--train-split", default="train")
ap.add_argument("--eval-split", default="val,test", help="virgüllü: her biri ayrı değerlendirilir")
ap.add_argument("--train-per-video", type=int, default=2)
ap.add_argument("--eval-per-video", type=int, default=1)
ap.add_argument("--eval-limit", type=int, default=0, help="hızlı deneme: en çok kaç değerlendirme kırpması")
ap.add_argument("--layers", default="17-23")
ap.add_argument("--group", choices=["all", "attn", "mlp"], default="all")
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--prompt", choices=["free", "thermal"], default="free")
ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="runs/lora")
args = ap.parse_args()

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from tvlm import vlm as V  # noqa: E402
from tvlm import weights as WT  # noqa: E402
from tvlm.data_antiuav import read_manifest  # noqa: E402

if args.threads:
    torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
random.seed(args.seed)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


def subset(split: str, per_video: int) -> list[dict]:
    rows = [r for r in read_manifest(Path(args.manifest)) if r["split"] == split]
    seen: dict = {}
    keep = []
    for r in rows:
        k = (r["video"], r["label"])
        if per_video == 0 or seen.get(k, 0) < per_video:
            keep.append(r)
            seen[k] = seen.get(k, 0) + 1
    return keep


train_rows = subset(args.train_split, args.train_per_video)
eval_sets = {}
for sp in [x.strip() for x in args.eval_split.split(",") if x.strip()]:
    rows = subset(sp, args.eval_per_video)
    if args.eval_limit:
        rows = ([r for r in rows if r["label"] == "1"][: (args.eval_limit + 1) // 2]
                + [r for r in rows if r["label"] == "0"][: args.eval_limit // 2])
    eval_sets[sp] = rows
print(f"eğitim {len(train_rows)} | değerlendirme " + ", ".join(f"{k} {len(v)}" for k, v in eval_sets.items()),
      flush=True)

dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
vlm = V.load_vlm(args.model, dtype=dtype, device=args.device, attn_implementation="sdpa")
layer_ids = WT.parse_layers(args.layers)
names = {"all": WT.ATTN + WT.MLP, "attn": WT.ATTN, "mlp": WT.MLP}[args.group]
alt = "|".join(n.replace(".", r"\.") for n in names)
regex = rf".*language_model\.layers\.({'|'.join(map(str, layer_ids))})\.({alt})"
cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, target_modules=regex,
                 bias="none")
model = get_peft_model(vlm.model, cfg)
for p in model.parameters():
    if p.requires_grad:
        p.data = p.data.float()  # adaptörler fp32, gövde dondurulmuş
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"LoRA katmanları {layer_ids} | eğitilebilir parametre {n_train:,}", flush=True)
vlm.model = model

cache: dict[str, tuple] = {}


def inputs_for(r: dict):
    if r["crop_id"] not in cache:
        inp = V.build_inputs(vlm, V.prepare_image(r["path"]), V.PROMPTS[args.prompt])
        ids = V.forced_sequence(vlm, inp, torch.zeros(0, dtype=torch.long), 0)
        cache[r["crop_id"]] = (inp, ids)
    return cache[r["crop_id"]]


def yes_no_logits(r: dict) -> torch.Tensor:
    inp, ids = inputs_for(r)
    # V.forward no_grad ile sarılı; eğitimde gradyan gerektiği için aynı çağrı burada
    kw = {}
    mm = inp.get("mm_token_type_ids")
    if mm is not None:
        pad = ids.shape[1] - mm.shape[1]
        mm = torch.cat([mm, mm.new_zeros(mm.shape[0], pad)], dim=1) if pad > 0 else mm
        kw["mm_token_type_ids"] = mm[:, : ids.shape[1]]
    lg = model(input_ids=ids, attention_mask=torch.ones_like(ids),
               pixel_values=inp["pixel_values"], image_grid_thw=inp["image_grid_thw"], **kw)
    last = lg.logits[0, -1].float()
    return torch.stack([last[vlm.no_id], last[vlm.yes_id]])  # sınıf 0 = NO, 1 = YES


@torch.no_grad()
def evaluate(rows: list[dict], split: str) -> dict:
    from sklearn.metrics import roc_auc_score
    model.eval()
    y, d = [], []
    with open(out / f"per_image_{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop_id", "label", "size_bin", "delta"])
        for r in rows:
            two = yes_no_logits(r)
            y.append(int(r["label"]))
            d.append(float(two[1] - two[0]))
            w.writerow([r["crop_id"], r["label"], r["size_bin"], f"{d[-1]:.4f}"])
    y, d = np.array(y), np.array(d)
    tpr, tnr = float((d[y == 1] > 0).mean()), float((d[y == 0] <= 0).mean())
    return {"auroc": float(roc_auc_score(y, d)), "tpr": tpr, "tnr": tnr, "bal_acc": (tpr + tnr) / 2,
            "mean_delta_pos": float(d[y == 1].mean()), "mean_delta_neg": float(d[y == 0].mean())}


opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                        weight_decay=0.0)
pos = [r for r in train_rows if r["label"] == "1"]
neg = [r for r in train_rows if r["label"] == "0"]
log = []
t0 = time.time()
model.train()
for step in range(1, args.steps + 1):
    r = random.choice(pos if step % 2 else neg)  # dengeli: sırayla drone'lu / drone'suz
    two = yes_no_logits(r)
    loss = torch.nn.functional.cross_entropy(two.unsqueeze(0), torch.tensor([int(r["label"])]))
    opt.zero_grad()
    loss.backward()
    opt.step()
    log.append(float(loss.detach()))
    if step % 20 == 0:
        print(f"  adım {step}/{args.steps} kayıp(son20)={np.mean(log[-20:]):.3f} "
              f"{time.time() - t0:.0f}s", flush=True)
    if len(cache) > 400:
        cache.clear()

cache.clear()
train_sec = round(time.time() - t0, 1)
model.eval()
evals = {sp: dict(evaluate(rows, sp), n=len(rows)) for sp, rows in eval_sets.items()}
res = {"layers": layer_ids, "group": args.group, "rank": args.rank, "steps": args.steps,
       "lr": args.lr, "seed": args.seed, "trainable_params": n_train, "train_n": len(train_rows),
       "loss_curve": log, "eval": evals, "text_nll": WT.text_nll(model, vlm.tok),
       "train_seconds": train_sec, "seconds": round(time.time() - t0, 1)}
json.dump(res, open(out / "lora_result.json", "w", encoding="utf-8"), indent=1)
model.save_pretrained(out / "adapter")
for sp, e in evals.items():
    print(f"{args.layers} [{sp}]: AUROC={e['auroc']:.3f} denge={e['bal_acc']:.3f} TPR={e['tpr']:.2f} "
          f"TNR={e['tnr']:.2f} Δ+={e['mean_delta_pos']:+.2f} Δ-={e['mean_delta_neg']:+.2f}")
print(f"dil sağlığı (metin kaybı) = {res['text_nll']:.3f}")
