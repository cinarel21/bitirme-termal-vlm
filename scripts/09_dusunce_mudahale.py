"""Düşünme düzeyinde ilk müdahale: düşünürken görüntüye dikkati güçlendirme ("gözlük").

İlk denemede model düşündükçe görüntüye bakmayı bırakıyordu (dikkat %10-13 -> %2-4).
Burada düşünce üretilirken seçilen katmanlarda görüntü tokenlarına giden dikkat
alpha katına çıkarılır (dikkat skoruna log(alpha) eklenir). Ağırlıklar ve istem değişmez;
yalnızca düşünme süreci değişir. Karar, düşünce bittikten sonra müdahalesiz okunur,
yani fark tamamen değişen düşünceden gelir.

Her kırpma için koşullar: base, boost@alpha...
Ölçütler: karar (YES-NO), doğruluk, düşünce uzunluğu, düşünce boyunca görüntüye dikkat.

python scripts/09_dusunce_mudahale.py --root $DATA --n 4 --neg --alpha 2,4 \
    --layers 17-23 --out /kaggle/working/mudahale
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tvlm.data_antiuav import FrameReader, find_videos  # noqa: E402
from tvlm.geometry import context_crop, random_negative_crop, size_bin  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--modality", choices=["rgb", "ir"], default="ir")
ap.add_argument("--split", default="val")
ap.add_argument("--n", type=int, default=4, help="drone'lu kırpma sayısı")
ap.add_argument("--neg", action="store_true", help="her kareden drone'suz kontrol kırpması da ekle")
ap.add_argument("--model", default="Qwen/Qwen3-VL-2B-Thinking")
ap.add_argument("--prompt", choices=["free", "thermal"], default="free")
ap.add_argument("--max-new", type=int, default=256)
ap.add_argument("--alpha", default="2,4", help="virgüllü dikkat çarpanları")
ap.add_argument("--layers", default="17-23", help="örn. 17-23 ya da 10,14,18")
ap.add_argument("--out", default="mudahale_out")
args = ap.parse_args()


def parse_layers(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",") if x.strip()]


alphas = [float(x) for x in args.alpha.split(",") if x.strip()]
boost_layers = parse_layers(args.layers)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

from PIL import Image  # noqa: E402

# 1) Kırpmalar (her videodan drone'un göründüğü ilk kare, istenen bölmeden)
crops, rng = [], random.Random(0)
for va in find_videos(Path(args.root), args.modality):
    if args.split and va.split != args.split:
        continue
    idx = next((i for i, (e, r) in enumerate(zip(va.exist, va.rects)) if e and r), None)
    if idx is None:
        continue
    reader = FrameReader(va.json_path.parent, args.modality)
    img = reader.read(idx)
    reader.close()
    H, W = img.shape[:2]
    box = va.rects[idx]
    c = context_crop(box, W, H)
    p = out / f"{va.video}_{idx}_pos.png"
    Image.fromarray(img[int(c.y):int(c.y + c.h), int(c.x):int(c.x + c.w)]).save(p)
    crops.append({"path": str(p), "video": va.video, "label": 1, "size_bin": size_bin(box)})
    if args.neg:
        nc = random_negative_crop(int(c.w), W, H, box, rng)
        if nc is not None:
            p = out / f"{va.video}_{idx}_neg.png"
            Image.fromarray(img[int(nc.y):int(nc.y + nc.h), int(nc.x):int(nc.x + nc.w)]).save(p)
            crops.append({"path": str(p), "video": va.video, "label": 0, "size_bin": "none"})
    if sum(x["label"] for x in crops) >= args.n:
        break
if not crops:
    sys.exit("Kırpma üretilemedi; --root ve --split değerlerini kontrol et.")
print(f"{len(crops)} kırpma ({args.split}), katmanlar={boost_layers}, alpha={alphas}", flush=True)

# 2) Model (özel dikkat fonksiyonuyla)
import torch  # noqa: E402
from tvlm import steer as S  # noqa: E402
from tvlm import vlm as V  # noqa: E402

attn = {"text_config": S.register_visual_boost(), "vision_config": "eager"}
vlm = V.load_vlm(args.model, attn_implementation=attn)
L = len(V.decoder_layers(vlm))
mid = list(range(L))
conds = [("base", 1.0)] + [(f"boost@{a:g}", a) for a in alphas]

results = []
for i, c in enumerate(crops):
    inputs = V.build_inputs(vlm, V.prepare_image(c["path"]), V.PROMPTS[args.prompt])
    img_pos = V.image_token_positions(vlm, inputs)
    rec = {**c, "conds": {}}
    for name, a in conds:
        torch.cuda.synchronize()
        t0 = time.time()
        if a == 1.0:
            gen = V.generate_reasoning(vlm, inputs, args.max_new)
        else:
            with S.visual_boost(a, boost_layers, img_pos):
                gen = V.generate_reasoning(vlm, inputs, args.max_new)
        torch.cuda.synchronize()
        secs = time.time() - t0
        rlen = V.reasoning_length(vlm, gen)
        finished = rlen < len(gen)
        # karar: düşüncenin sonunda, müdahalesiz okunur
        ids = V.forced_sequence(vlm, inputs, gen, rlen)
        o = V.forward(vlm, inputs, ids)
        d = V.logit_diff(vlm, o.logits[0, -1].float())
        del o
        att = V.visual_attention_shares(vlm, inputs, gen[:rlen], layers=mid)["image"].mean(0) \
            if rlen else np.array([])
        torch.cuda.empty_cache()
        rec["conds"][name] = {
            "logit_diff": d, "correct": bool((d > 0) == bool(c["label"])),
            "reasoning_len": rlen, "finished": finished, "secs": secs,
            "image_attention_mean": float(att.mean()) if len(att) else None,
            "image_attention_last32": float(att[-32:].mean()) if len(att) >= 32 else None,
            "image_attention": [float(v) for v in att],
            "reasoning": vlm.tok.decode(gen, skip_special_tokens=True),
        }
    results.append(rec)
    gt = "DRONE" if c["label"] else "YOK"
    print(f"\n[{i + 1}/{len(crops)}] {Path(c['path']).name}  (gerçek: {gt})", flush=True)
    for name, _ in conds:
        r = rec["conds"][name]
        am = r["image_attention_mean"]
        print(f"  {name:<10} YES-NO={r['logit_diff']:+6.2f} {'✓' if r['correct'] else '✗'}"
              f"  düşünce={r['reasoning_len']:>3} tok{' (bitti)' if r['finished'] else ''}"
              f"  görüntüye dikkat={am if am is None else round(am, 3)}", flush=True)
    print(f"  base düşünce: {rec['conds']['base']['reasoning'][:160]!r}")
    last = conds[-1][0]
    print(f"  {last} düşünce: {rec['conds'][last]['reasoning'][:160]!r}")

with open(out / "mudahale_results.json", "w", encoding="utf-8") as f:
    json.dump({"layers": boost_layers, "alphas": alphas, "prompt": args.prompt,
               "split": args.split, "results": results}, f, ensure_ascii=False, indent=2)

print(f"\nÖZET (istem={args.prompt}, katmanlar={args.layers})")
print(f"{'koşul':<11}{'drone`lu doğru':>16}{'drone`suz doğru':>17}{'ort. YES-NO (+)':>17}"
      f"{'düşünce':>9}{'dikkat':>8}")
for name, _ in conds:
    rows = [r["conds"][name] for r in results]
    pos = [r for r, c in zip(rows, results) if c["label"] == 1]
    neg = [r for r, c in zip(rows, results) if c["label"] == 0]
    att = [r["image_attention_mean"] for r in rows if r["image_attention_mean"] is not None]
    print(f"{name:<11}{sum(r['correct'] for r in pos):>11}/{len(pos):<4}"
          f"{sum(r['correct'] for r in neg):>12}/{len(neg):<4}"
          f"{np.mean([r['logit_diff'] for r in pos]):>+17.2f}"
          f"{np.mean([r['reasoning_len'] for r in rows]):>9.0f}"
          f"{(np.mean(att) if att else float('nan')):>8.3f}")
print(f"\nSonuçlar: {out / 'mudahale_results.json'}")
