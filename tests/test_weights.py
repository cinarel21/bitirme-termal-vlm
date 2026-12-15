import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tvlm import weights as W  # noqa: E402


class _Attn(torch.nn.Module):
    def __init__(self, d, kv):
        super().__init__()
        self.q_proj = torch.nn.Linear(d, d, bias=False)
        self.k_proj = torch.nn.Linear(d, kv, bias=False)
        self.v_proj = torch.nn.Linear(d, kv, bias=False)
        self.o_proj = torch.nn.Linear(d, d, bias=False)


class _Mlp(torch.nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate_proj = torch.nn.Linear(d, f, bias=False)
        self.up_proj = torch.nn.Linear(d, f, bias=False)
        self.down_proj = torch.nn.Linear(f, d, bias=False)


class _Block(torch.nn.Module):
    def __init__(self, d=16, kv=8, f=48):
        super().__init__()
        self.self_attn = _Attn(d, kv)
        self.mlp = _Mlp(d, f)


def _layers(n=6):
    torch.manual_seed(0)
    return torch.nn.ModuleList([_Block() for _ in range(n)])


def test_parse_layers():
    assert W.parse_layers("17-23") == list(range(17, 24))
    assert W.parse_layers("8,10, 12") == [8, 10, 12]
    assert W.parse_layers("5") == [5]


def test_ww_name():
    assert W.ww_name("17.mlp.down_proj") == (17, "mlp.down_proj")
    assert W.ww_name("model.layers.3.self_attn.q_proj") == (3, "self_attn.q_proj")
    assert W.ww_name("lm_head") is None


def test_low_rank_is_exact_rank_and_optimal():
    torch.manual_seed(1)
    A = torch.randn(20, 12)
    for k in (1, 3, 12):
        B = W.low_rank(A, k)
        assert torch.linalg.matrix_rank(B) == k
    # Eckart–Young: hata, atılan tekil değerlerin kareleri toplamının köküdür
    s = torch.linalg.svdvals(A)
    err = torch.linalg.norm(A - W.low_rank(A, 4))
    assert torch.isclose(err, s[4:].pow(2).sum().sqrt(), atol=1e-4)
    # tam rank: değişmez
    assert torch.allclose(W.low_rank(A, 12), A, atol=1e-5)


def test_applied_restores_weights_exactly():
    layers = _layers()
    before = {n: p.detach().clone() for n, p in layers.named_parameters()}
    edits = W.plan_fraction(layers, [2, 3], 0.25)
    assert len(edits) == 2 * 7
    with W.applied(layers, edits):
        q = W.get_linear(layers, 2, "self_attn.q_proj").weight
        assert torch.linalg.matrix_rank(q) == W.rank_of_fraction(q.shape, 0.25)
        untouched = W.get_linear(layers, 0, "self_attn.q_proj").weight
        assert torch.equal(untouched, before["0.self_attn.q_proj.weight"])
    for n, p in layers.named_parameters():
        assert torch.equal(p, before[n]), n


def test_applied_restores_on_error():
    layers = _layers()
    before = W.get_linear(layers, 1, "mlp.up_proj").weight.detach().clone()
    with pytest.raises(RuntimeError):
        with W.applied(layers, [W.Edit(1, "mlp.up_proj", 2)]):
            raise RuntimeError("boom")
    assert torch.equal(W.get_linear(layers, 1, "mlp.up_proj").weight, before)


def test_plan_tail_filters_by_alpha_layer_and_group():
    details = [
        {"longname": "4.mlp.down_proj", "alpha": 8.0, "num_pl_spikes": 5},
        {"longname": "4.self_attn.q_proj", "alpha": 4.0, "num_pl_spikes": 9},   # α düşük
        {"longname": "1.mlp.up_proj", "alpha": 9.0, "num_pl_spikes": 7},       # katman dışı
        {"longname": "5.self_attn.k_proj", "alpha": 7.5, "num_pl_spikes": 3},
        {"longname": "5.mlp.gate_proj", "alpha": float("nan"), "num_pl_spikes": 3},
    ]
    e = W.plan_tail(details, [4, 5], alpha_min=6.0)
    assert e == [W.Edit(4, "mlp.down_proj", 5), W.Edit(5, "self_attn.k_proj", 3)]
    assert W.plan_tail(details, [4, 5], 6.0, group="mlp") == [W.Edit(4, "mlp.down_proj", 5)]


def test_shift_plan_keeps_fraction_and_types():
    layers = _layers()
    edits = [W.Edit(4, "mlp.down_proj", 4), W.Edit(5, "self_attn.k_proj", 2)]
    ctl = W.shift_plan(layers, edits, -3)
    assert [(e.layer, e.matrix) for e in ctl] == [(1, "mlp.down_proj"), (2, "self_attn.k_proj")]
    assert [e.keep for e in ctl] == [4, 2]  # aynı şekil -> aynı rank
    assert 0 < W.removed_fraction(layers, ctl) < 1
