"""Ağırlıkları doğrudan değiştirme deneyi (eğitimsiz, veri gerektirmeyen düzenleme).

Soru: WeightWatcher'ın "zayıf eğitilmiş" (α > 6) dediği 17–23. katmanlar, kararın YES'ten
NO'ya döndüğü katmanlarla aynı. Bu katmanlardaki matrislerin gürültüye benzeyen küçük
tekil bileşenlerini atarsak (LASER / WeightWatcher SVDSmoothing tarzı) model drone'u
daha iyi ayırt eder mi? Aynı düzenleme başka katmanlarda yapılınca (kontrol) ne olur?

Koşul yazımı (noktalı virgülle ayrılır):
  base                       düzenleme yok
  frac:17-23:0.2[:grup]      17–23'te gruptaki her matrisin rankının %20'sini tut (LASER tarzı)
  tail:17-23:6[:grup]        17–23'te α>6 olan matrislerde yalnız güç yasası kuyruğunu tut
                             (tutulan rank = WeightWatcher num_pl_spikes; veri gerektirmez)
  <koşul>@-9                 aynı düzenleme, aynı rank oranıyla 9 katman aşağıda (kontrol)
  grup: all | attn | mlp (varsayılan all)

Ölçüt: B=0 kararı (düşünmeden hemen karar) için Δ = logit(YES) − logit(NO).
  TPR = drone'lu kırpmada Δ>0 oranı, TNR = drone'suzda Δ<0 oranı,
  denge doğruluğu = (TPR+TNR)/2, AUROC = Δ'nın drone'lu/drone'suzu ayırma gücü (eşikten bağımsız).
  AUROC farkı için görüntüler üzerinde eşli bootstrap %95 aralığı.
  Dil sağlığı: birkaç İngilizce cümlede token başına ortalama kayıp (NLL); bozulma kontrolü.

Kullanım (önce 08_weightwatcher.py ile ww_details.csv üret):
  python scripts/10_agirlik_duzenleme.py --manifest crops/manifest_ir.csv --split val \
      --per-video 1 --ww-csv runs/ww/ww_details.csv --out runs/agirlik_val \
      --conditions "base;frac:17-23:0.2;frac:17-23:0.2@-9;tail:17-23:6;tail:17-23:6@-9"
Seçim kuralı (önceden belirlenmiş): val'de AUROC'u en yüksek 17–23 koşulu seçilir, test'te
yalnız o koşul + kontrolü + base koşulur.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
ap.add_argument("--manifest", required=True)
ap.add_argument("--split", default="val")
ap.add_argument("--per-video", type=int, default=1, help="video başına en çok kaç kare (0 = hepsi)")
ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için en çok kaç kırpma")
ap.add_argument("--ww-csv", default="", help="tail koşulları için WeightWatcher ayrıntı tablosu")
ap.add_argument("--conditions", default="base;frac:17-23:0.2;frac:17-23:0.2@-9")
ap.add_argument("--prompt", choices=["free", "thermal"], default="free")
ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
ap.add_argument("--device", default="cpu")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--think-n", type=int, default=0, help="düşünme kontrolü: ilk N drone'lu kırpma")
ap.add_argument("--think-budget", type=int, default=128)
ap.add_argument("--think-neg", action="store_true", help="düşünme kontrolüne ilk N drone'suz kırpmayı da ekle")
ap.add_argument("--adapter", default="",
                help="LoRA adaptör klasörü (11_lora_hedefli.py çıktısı); yalnız 'base' koşuluyla, adaptörlü modeli ölçer")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", default="runs/agirlik")
args = ap.parse_args()

import torch  # noqa: E402
from tvlm import vlm as V  # noqa: E402
from tvlm import weights as WT  # noqa: E402
from tvlm.data_antiuav import read_manifest  # noqa: E402
from tvlm.steer import parse_decision  # noqa: E402

if args.threads:
    torch.set_num_threads(args.threads)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- veri
rows = [r for r in read_manifest(Path(args.manifest)) if r["split"] == args.split]
if args.per_video:
    seen: dict[tuple[str, str], int] = {}
    keep = []
    for r in rows:
        k = (r["video"], r["label"])
        if seen.get(k, 0) < args.per_video:
            keep.append(r)
            seen[k] = seen.get(k, 0) + 1
    rows = keep
if args.limit:
    pos = [r for r in rows if r["label"] == "1"][: (args.limit + 1) // 2]
    neg = [r for r in rows if r["label"] == "0"][: args.limit // 2]
    rows = pos + neg
n_pos = sum(r["label"] == "1" for r in rows)
print(f"{args.split}: {len(rows)} kırpma ({n_pos} drone'lu, {len(rows) - n_pos} drone'suz)", flush=True)

# ----------------------------------------------------------------------------- model
dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
vlm = V.load_vlm(args.model, dtype=dtype, device=args.device, attn_implementation="sdpa")
layers = V.decoder_layers(vlm)  # adaptörden önce: PeftModel sarmalayıcısında yol farklı
if args.adapter:
    from peft import PeftModel
    vlm.model = PeftModel.from_pretrained(vlm.model, args.adapter).eval()  # adaptör fp32, gövde bf16
    print(f"adaptör yüklendi: {args.adapter}", flush=True)
details = None
if args.ww_csv:
    import pandas as pd
    details = pd.read_csv(args.ww_csv)


def build_plan(spec: str) -> list:
    shift = 0
    if "@" in spec:
        spec, s = spec.split("@")
        shift = int(s)
    parts = spec.split(":")
    kind = parts[0]
    if kind == "base":
        return []
    which = WT.parse_layers(parts[1])
    group = parts[3] if len(parts) > 3 else "all"
    if kind == "frac":
        edits = WT.plan_fraction(layers, which, float(parts[2]), group)
    elif kind == "tail":
        if details is None:
            raise SystemExit("tail koşulu için --ww-csv gerekli")
        edits = WT.plan_tail(details, which, float(parts[2]), group)
    else:
        raise SystemExit(f"bilinmeyen koşul: {spec}")
    return WT.shift_plan(layers, edits, shift) if shift else edits


@torch.no_grad()
def decision_delta(r: dict) -> float:
    inp = V.build_inputs(vlm, V.prepare_image(r["path"]), V.PROMPTS[args.prompt])
    ids = V.forced_sequence(vlm, inp, torch.zeros(0, dtype=torch.long), 0)
    o = V.forward(vlm, inp, ids)
    return V.logit_diff(vlm, o.logits[0, -1].float())


@torch.no_grad()
def think(r: dict) -> dict:
    inp = V.build_inputs(vlm, V.prepare_image(r["path"]), V.PROMPTS[args.prompt])
    gen = V.generate_reasoning(vlm, inp, max_new_tokens=args.think_budget)
    rlen = V.reasoning_length(vlm, gen)
    ids = V.forced_sequence(vlm, inp, gen, min(args.think_budget, rlen))
    d = V.logit_diff(vlm, V.forward(vlm, inp, ids).logits[0, -1].float())
    txt = vlm.tok.decode(gen, skip_special_tokens=True)
    return {"delta_think": d, "reason_len": rlen, "self_decision": parse_decision(txt), "text": txt}


# ----------------------------------------------------------------------------- ölçütler
def auroc(y: np.ndarray, s: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def metrics(y: np.ndarray, d: np.ndarray) -> dict:
    tpr = float((d[y == 1] > 0).mean()) if (y == 1).any() else float("nan")
    tnr = float((d[y == 0] <= 0).mean()) if (y == 0).any() else float("nan")
    # örneklem içi en iyi eşik (yalnız raporlama; test'te val'den gelen eşik kullanılmalı)
    best_t, best_b = 0.0, -1.0
    for t in np.unique(d):
        b = 0.5 * ((d[y == 1] >= t).mean() + (d[y == 0] < t).mean())
        if b > best_b:
            best_t, best_b = float(t), float(b)
    return {"mean_delta_pos": float(d[y == 1].mean()), "mean_delta_neg": float(d[y == 0].mean()),
            "tpr": tpr, "tnr": tnr, "bal_acc": 0.5 * (tpr + tnr), "auroc": auroc(y, d),
            "best_thr": best_t, "bal_acc_best_thr": best_b}


def boot_diff(y: np.ndarray, a: np.ndarray, b: np.ndarray, n: int, seed: int = 0) -> list:
    """AUROC(b) − AUROC(a) için eşli bootstrap %95 aralığı (aynı görüntüler yeniden örneklenir)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    diffs = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        diffs.append(auroc(y[idx], b[idx]) - auroc(y[idx], a[idx]))
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


# ----------------------------------------------------------------------------- koşular
per_img_path = out / "per_image.csv"
done: dict[tuple[str, str], float] = {}
if per_img_path.exists():  # yarıda kalan koşuya devam
    for r in csv.DictReader(open(per_img_path, encoding="utf-8")):
        done[(r["condition"], r["crop_id"])] = float(r["delta"])
fout = open(per_img_path, "a", newline="", encoding="utf-8")
w = csv.writer(fout)
if not done:
    w.writerow(["condition", "crop_id", "label", "size_bin", "delta"])

conds = [c.strip() for c in args.conditions.split(";") if c.strip()]
if args.adapter and conds != ["base"]:
    raise SystemExit("--adapter yalnız --conditions base ile kullanılır")
y = np.array([int(r["label"]) for r in rows])
deltas: dict[str, np.ndarray] = {}
summary: dict[str, dict] = {}
thinking: dict[str, list] = {}
for c in conds:
    plan = build_plan(c)
    t0 = time.time()
    with WT.applied(layers, plan):
        ds = []
        for i, r in enumerate(rows):
            key = (c, r["crop_id"])
            if key not in done:
                done[key] = decision_delta(r)
                w.writerow([c, r["crop_id"], r["label"], r["size_bin"], f"{done[key]:.4f}"])
                fout.flush()
            ds.append(done[key])
            if (i + 1) % 25 == 0:
                print(f"  [{c}] {i + 1}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
        nll = WT.text_nll(vlm.model, vlm.tok)
        if args.think_n:
            thinking[c] = []
            pick = [r for r in rows if r["label"] == "1"][: args.think_n]
            if args.think_neg:
                pick += [r for r in rows if r["label"] == "0"][: args.think_n]
            for r in pick:
                th = think(r)
                th["crop_id"] = r["crop_id"]
                th["label"] = int(r["label"])
                thinking[c].append(th)
                print(f"  [{c}] düşünme {r['crop_id']}: Δ={th['delta_think']:+.2f} "
                      f"uzunluk={th['reason_len']} karar={th['self_decision']}", flush=True)
    deltas[c] = np.array(ds)
    m = metrics(y, deltas[c])
    m.update({"n_matrices": len(plan), "layers": sorted({e.layer for e in plan}),
              "removed_rank_frac": WT.removed_fraction(layers, plan), "text_nll": nll,
              "seconds": round(time.time() - t0, 1)})
    if "base" in deltas and c != "base":
        m["auroc_diff_vs_base_ci95"] = boot_diff(y, deltas["base"], deltas[c], args.boot)
        m["mean_shift_pos"] = float((deltas[c] - deltas["base"])[y == 1].mean())
        m["mean_shift_neg"] = float((deltas[c] - deltas["base"])[y == 0].mean())
    if thinking.get(c):
        tp = [t for t in thinking[c] if t["label"] == 1]
        m["think_mean_delta"] = float(np.mean([t["delta_think"] for t in tp]))
        m["think_yes_rate"] = float(np.mean([t["self_decision"] == 1 for t in tp]))
        m["think_mean_len"] = float(np.mean([t["reason_len"] for t in tp]))
        tn = [t for t in thinking[c] if t["label"] == 0]
        if tn:
            m["think_mean_delta_neg"] = float(np.mean([t["delta_think"] for t in tn]))
    summary[c] = m
    print(f"{c:28s} AUROC={m['auroc']:.3f} denge={m['bal_acc']:.3f} TPR={m['tpr']:.2f} "
          f"TNR={m['tnr']:.2f} Δ+={m['mean_delta_pos']:+.2f} Δ-={m['mean_delta_neg']:+.2f} "
          f"NLL={nll:.3f} matris={len(plan)}", flush=True)
    json.dump({"split": args.split, "n": len(rows), "n_pos": int(y.sum()), "prompt": args.prompt,
               "dtype": args.dtype, "conditions": summary},
              open(out / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    if thinking:
        json.dump(thinking, open(out / "thinking.json", "w", encoding="utf-8"), indent=1,
                  ensure_ascii=False)
fout.close()

print("\nÖZET (B=0, Δ = logit YES − logit NO)")
print(f"{'koşul':28s} {'AUROC':>6s} {'ΔAUROC %95':>16s} {'denge':>6s} {'TPR':>5s} {'TNR':>5s} "
      f"{'NLL':>6s}")
for c, m in summary.items():
    ci = m.get("auroc_diff_vs_base_ci95")
    cis = f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else ""
    print(f"{c:28s} {m['auroc']:6.3f} {cis:>16s} {m['bal_acc']:6.3f} {m['tpr']:5.2f} "
          f"{m['tnr']:5.2f} {m['text_nll']:6.3f}")
