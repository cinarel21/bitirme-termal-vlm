"""Ağırlıkları doğrudan değiştirme: WeightWatcher'a göre seçilen matrislerde SVD ile rank azaltma.

Fikir (iki kaynaktan):
  * LASER (Sharma, Ash, Misra; ICLR 2024; arXiv 2312.13558): seçilmiş katmanlardaki ağırlık
    matrislerinin küçük tekil değerli bileşenleri atılınca (en iyi rank-k yaklaşımı) bazı
    muhakeme görevlerinde doğruluk artıyor; kazanç genelde geç katmanlardan geliyor.
  * WeightWatcher / ağır kuyruklu öz-düzenlileştirme (Martin & Mahoney; arXiv 1810.01075):
    öz değer dağılımının güç yasası kuyruğu öğrenilmiş korelasyonları, Marchenko–Pastur
    gövdesi ise gürültüye benzeyen kısmı taşır. α > 6 olan matrislerde kuyruk zayıf.
    SVDSmoothing yalnızca kuyruktaki bileşenleri tutar; veri gerektirmez.

Bu modül eğitim yapmaz: yalnızca seçilen matrisleri rank-k yaklaşımıyla değiştirir ve
`applied(...)` bağlamından çıkınca özgün ağırlıkları geri yükler.
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch

ATTN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
GROUPS = {"all": ATTN + MLP, "attn": ATTN, "mlp": MLP}


@dataclass(frozen=True)
class Edit:
    layer: int      # dil modeli katmanı (0..27)
    matrix: str     # ör. "mlp.down_proj"
    keep: int       # tutulan rank (en büyük `keep` tekil bileşen)


def parse_layers(spec: str) -> list[int]:
    """'17-23' -> [17..23], '8,10,12' -> [8, 10, 12], '5' -> [5]."""
    out: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-"))
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    return out


def ww_name(longname: str) -> tuple[int, str] | None:
    """WeightWatcher 'longname' -> (katman, matris). Ör. '17.mlp.down_proj' -> (17, 'mlp.down_proj')."""
    m = re.match(r"^(?:.*?layers\.)?(\d+)\.(.+)$", str(longname))
    if not m:
        return None
    return int(m.group(1)), m.group(2)


def low_rank(W: torch.Tensor, k: int) -> torch.Tensor:
    """W'nin en iyi rank-k yaklaşımı (Eckart–Young): en büyük k tekil bileşen tutulur."""
    W32 = W.detach().float()
    k = int(max(1, min(k, min(W32.shape))))
    U, S, Vh = torch.linalg.svd(W32, full_matrices=False)
    return (U[:, :k] * S[:k]) @ Vh[:k]


def rank_of_fraction(shape: Sequence[int], rho: float) -> int:
    return int(max(1, round(float(rho) * min(shape[0], shape[1]))))


def get_linear(layers: torch.nn.ModuleList, layer: int, matrix: str) -> torch.nn.Linear:
    m = layers[layer]
    for p in matrix.split("."):
        m = getattr(m, p)
    return m


def plan_fraction(layers: torch.nn.ModuleList, which: Iterable[int], rho: float,
                  group: str = "all") -> list[Edit]:
    """Seçilen katmanlarda gruptaki her matrisin rankının rho kadarını tut (LASER tarzı)."""
    edits = []
    for li in which:
        for name in GROUPS[group]:
            W = get_linear(layers, li, name).weight
            edits.append(Edit(li, name, rank_of_fraction(W.shape, rho)))
    return edits


def plan_tail(details, which: Iterable[int], alpha_min: float,
              group: str = "all") -> list[Edit]:
    """WeightWatcher'a göre: seçilen katmanlarda α > alpha_min olan matrislerde yalnızca güç
    yasası kuyruğundaki bileşenleri tut (tutulan rank = num_pl_spikes). Veri gerektirmez.

    details: WeightWatcher analyze() çıktısı (pandas DataFrame ya da dict listesi);
    'longname' (yoksa 'name'), 'alpha', 'num_pl_spikes' sütunları gerekir.
    """
    rows = details.to_dict("records") if hasattr(details, "to_dict") else list(details)
    want = set(which)
    allowed = set(GROUPS[group])
    edits = []
    for r in rows:
        key = ww_name(r.get("longname", r.get("name")))
        if key is None:
            continue
        li, name = key
        if li not in want or name not in allowed:
            continue
        a, spikes = r.get("alpha"), r.get("num_pl_spikes")
        if a is None or spikes is None or a != a or spikes != spikes:  # NaN kontrolü
            continue
        if float(a) > alpha_min and int(spikes) >= 1:
            edits.append(Edit(li, name, int(spikes)))
    return sorted(edits, key=lambda e: (e.layer, e.matrix))


def shift_plan(layers: torch.nn.ModuleList, edits: Sequence[Edit], shift: int) -> list[Edit]:
    """Kontrol: aynı matris türlerine, aynı tutulan rank ORANIYLA, `shift` kadar kaydırılmış
    katmanlarda aynı düzenlemeyi uygula (ör. 17–23 -> 8–14 için shift = -9)."""
    out = []
    for e in edits:
        src = get_linear(layers, e.layer, e.matrix).weight
        dst = get_linear(layers, e.layer + shift, e.matrix).weight
        frac = e.keep / min(src.shape)
        out.append(Edit(e.layer + shift, e.matrix, rank_of_fraction(dst.shape, frac)))
    return out


def removed_fraction(layers: torch.nn.ModuleList, edits: Sequence[Edit]) -> float:
    """Düzenlenen matrislerde atılan rank oranının ortalaması (raporlama için)."""
    if not edits:
        return 0.0
    fr = []
    for e in edits:
        W = get_linear(layers, e.layer, e.matrix).weight
        fr.append(1.0 - e.keep / min(W.shape))
    return float(sum(fr) / len(fr))


# Dil sağlığı kontrolü: düzenleme modelin genel dilini bozdu mu? (token başına ortalama kayıp)
SANITY_TEXTS = (
    "The river flows through the valley and reaches the sea after a long journey across the plains.",
    "To make a cup of tea, boil the water, add the tea leaves, and wait three minutes before pouring.",
    "Thermal cameras measure infrared radiation, so warm objects appear bright even at night.",
    "The committee will meet on Monday to discuss the budget for the next academic year.",
    "A small quadcopter has four rotors driven by electric motors and carries a lithium battery.",
    "Photosynthesis converts light energy into chemical energy that is stored in glucose molecules.",
)


@torch.no_grad()
def text_nll(model: torch.nn.Module, tok, texts: Sequence[str] = SANITY_TEXTS) -> float:
    """Metin-yalnız girdide token başına ortalama negatif log-olabilirlik (düşük = iyi)."""
    tot, n = 0.0, 0
    dev = next(model.parameters()).device
    for t in texts:
        ids = tok(t, return_tensors="pt").input_ids.to(dev)
        lg = model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0, :-1].float()
        tot += float(torch.nn.functional.cross_entropy(lg, ids[0, 1:], reduction="sum"))
        n += ids.shape[1] - 1
    return tot / n


@contextmanager
def applied(layers: torch.nn.ModuleList, edits: Sequence[Edit]):
    """Düzenlemeleri uygula; bağlamdan çıkınca özgün ağırlıkları birebir geri yükle."""
    saved: dict[tuple[int, str], torch.Tensor] = {}
    try:
        for e in edits:
            lin = get_linear(layers, e.layer, e.matrix)
            key = (e.layer, e.matrix)
            if key not in saved:
                saved[key] = lin.weight.data.clone()
            lin.weight.data.copy_(low_rank(saved[key], e.keep).to(lin.weight.dtype))
        yield
    finally:
        for (li, name), w in saved.items():
            get_linear(layers, li, name).weight.data.copy_(w)
