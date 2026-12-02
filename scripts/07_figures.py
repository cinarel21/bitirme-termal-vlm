"""Sunum ve rapor için şekiller.

Veri şekilleri (model gerekmez):
  python scripts/07_figures.py data --root /kaggle/input/<veri> --out figures
Model şekilleri (00_smoke_test.py çıktısından):
  python scripts/07_figures.py model --results smoke_out/smoke_results.json --out figures
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tvlm.data_antiuav import FrameReader, find_videos, inpaint_box  # noqa: E402
from tvlm.geometry import box_in_crop, context_crop, random_negative_crop, size_bin  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as patches  # noqa: E402

plt.rcParams.update({"font.size": 12, "figure.dpi": 150, "savefig.bbox": "tight"})


def first_drone_frame(va):
    return next((i for i, (e, r) in enumerate(zip(va.exist, va.rects)) if e and r), None)


def draw_box(ax, box, color="#4C7DFF"):
    ax.add_patch(patches.Rectangle((box.x, box.y), box.w, box.h, fill=False, lw=2, ec=color))


def fig_data(root: Path, out: Path, n: int, seed: int) -> None:
    ir = {(v.split, v.video): v for v in find_videos(root, "ir")}
    rgb = {(v.split, v.video): v for v in find_videos(root, "rgb")}
    print(f"IR video: {len(ir)}  RGB video: {len(rgb)}")

    # 1) Veri seti özeti: bölme başına video sayısı ve drone boyutu dağılımı
    per_split = Counter(k[0] for k in ir)
    sizes, exist_rate = [], []
    for va in ir.values():
        exist_rate.append(np.mean(va.exist) if len(va) else 0)
        sizes += [np.sqrt(r.w * r.h) for r in va.rects if r is not None]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].bar(list(per_split), list(per_split.values()), color="#FF6B35")
    axs[0].set_title("Termal video sayısı (bölme)")
    axs[1].hist(sizes, bins=60, color="#4C7DFF")
    for t in (16, 32, 96):
        axs[1].axvline(t, color="k", ls="--", lw=1)
    axs[1].set_xlabel("drone boyutu √(w·h) [piksel]")
    axs[1].set_title("Drone boyutu dağılımı (termal)")
    fig.savefig(out / "01_veri_ozeti.png")
    plt.close(fig)
    summary = {"ir_videos": len(ir), "rgb_videos": len(rgb), "per_split": dict(per_split),
               "ir_boxes": len(sizes), "size_median_px": float(np.median(sizes)) if sizes else None,
               "size_bins": dict(Counter("tiny" if s < 16 else "small" if s < 32 else
                                         "medium" if s < 96 else "large" for s in sizes)),
               "mean_exist_rate": float(np.mean(exist_rate)) if exist_rate else None}
    (out / "veri_ozeti.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # 2) Aynı videonun termal ve renkli karesi, drone kutusuyla
    keys = [k for k in ir if k in rgb][:n]
    if keys:
        fig, axs = plt.subplots(len(keys), 2, figsize=(10, 3.6 * len(keys)), squeeze=False)
        for row, k in enumerate(keys):
            for col, (name, va) in enumerate((("Termal (IR)", ir[k]), ("Renkli (RGB)", rgb[k]))):
                ax = axs[row, col]
                i = first_drone_frame(va)
                ax.axis("off")
                if i is None:
                    continue
                rd = FrameReader(va.json_path.parent, va.modality)
                ax.imshow(rd.read(i), cmap="inferno" if va.modality == "ir" else None)
                rd.close()
                draw_box(ax, va.rects[i], "#00E5FF")
                ax.set_title(f"{name} · {k[1]} · kare {i}", fontsize=10)
        fig.savefig(out / "02_termal_rgb_ornekler.png")
        plt.close(fig)

    # 3) Kırpmalar: pozitif / drone silinmiş / negatif
    import random
    rng = random.Random(seed)
    vids = list(ir.values())[:n]
    fig, axs = plt.subplots(len(vids), 3, figsize=(9, 3.1 * len(vids)), squeeze=False)
    for row, va in enumerate(vids):
        i = first_drone_frame(va)
        for ax in axs[row]:
            ax.axis("off")
        if i is None:
            continue
        rd = FrameReader(va.json_path.parent, "ir")
        img = rd.read(i)
        rd.close()
        H, W = img.shape[:2]
        box = va.rects[i]
        c = context_crop(box, W, H)
        sub = img[int(c.y):int(c.y + c.h), int(c.x):int(c.x + c.w)]
        inner = box_in_crop(box, c)
        neg = random_negative_crop(int(c.w), W, H, box, rng)
        axs[row, 0].imshow(sub)
        draw_box(axs[row, 0], inner, "#00E5FF")
        axs[row, 0].set_title(f"Pozitif ({size_bin(box)})", fontsize=10)
        axs[row, 1].imshow(inpaint_box(sub, inner))
        axs[row, 1].set_title("Drone silinmiş", fontsize=10)
        if neg is not None:
            axs[row, 2].imshow(img[int(neg.y):int(neg.y + neg.h), int(neg.x):int(neg.x + neg.w)])
            axs[row, 2].set_title("Negatif (aynı kare)", fontsize=10)
    fig.savefig(out / "03_kirpmalar.png")
    plt.close(fig)


def fig_model(results: Path, out: Path) -> None:
    rs = json.loads(results.read_text("utf-8"))
    names = [Path(r["path"]).stem[-18:] for r in rs]

    # 4) Bütçeye göre karar (YES-NO logit farkı)
    fig, ax = plt.subplots(figsize=(7, 4))
    for r, nm in zip(rs, names):
        bs = sorted(int(b) for b in r["logit_diff"])
        ax.plot(bs, [r["logit_diff"][str(b)] for b in bs], marker="o", label=nm)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("düşünme bütçesi (token)")
    ax.set_ylabel("YES − NO logit farkı  (>0 = drone)")
    ax.set_title("Düşündükçe karar nasıl değişiyor?")
    ax.legend(fontsize=8)
    fig.savefig(out / "04_butce_karar.png")
    plt.close(fig)

    # 5) Logit lens: hangi katmanda karar beliriyor?
    if all("lens_curve" in r for r in rs):
        fig, ax = plt.subplots(figsize=(7, 4))
        for r, nm in zip(rs, names):
            b = max(r["lens_curve"], key=int)
            ax.plot(r["lens_curve"][b], label=f"{nm} (B={b})")
        ax.axhline(0, color="k", lw=1)
        ax.set_xlabel("katman")
        ax.set_ylabel("YES − NO (logit lens)")
        ax.set_title("Karar hangi katmanda oluşuyor?")
        ax.legend(fontsize=8)
        fig.savefig(out / "05_logit_lens.png")
        plt.close(fig)

    # 6) Düşünme boyunca görüntüye giden dikkat
    if any(r.get("image_attention") for r in rs):
        fig, ax = plt.subplots(figsize=(7, 4))
        for r, nm in zip(rs, names):
            a = np.array(r.get("image_attention") or [])
            if len(a) >= 8:
                k = 8
                ax.plot(np.convolve(a, np.ones(k) / k, mode="valid"), label=nm)
        ax.set_xlabel("düşünme adımı (token)")
        ax.set_ylabel("görüntüye giden dikkat payı")
        ax.set_title("Düşündükçe görüntüye bakıyor mu?")
        ax.legend(fontsize=8)
        fig.savefig(out / "06_dikkat.png")
        plt.close(fig)

    # Düşünce metinleri (sunumda örnek göstermek için)
    with open(out / "dusunce_ornekleri.txt", "w", encoding="utf-8") as f:
        for r in rs:
            f.write(f"=== {Path(r['path']).name} | {r['reasoning_len']} token\n{r['reasoning']}\n\n")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
d = sub.add_parser("data")
d.add_argument("--root", required=True)
d.add_argument("--n", type=int, default=4)
d.add_argument("--seed", type=int, default=0)
d.add_argument("--out", default="figures")
m = sub.add_parser("model")
m.add_argument("--results", required=True)
m.add_argument("--out", default="figures")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
if args.cmd == "data":
    fig_data(Path(args.root), out, args.n, args.seed)
else:
    fig_model(Path(args.results), out)
print(f"Şekiller: {out.resolve()}")
