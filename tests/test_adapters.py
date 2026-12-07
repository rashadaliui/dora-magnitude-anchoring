"""
Implementation checks promised in Part 1 (Sections 3.3 and 3.5).

Run:  python -m tests.test_adapters      (or:  pytest tests/)
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from dora_anchor.adapters import DoRALinear, LoRALinear, magnitude_penalty


def _base(d=12, k=10, seed=0):
    torch.manual_seed(seed)
    return nn.Linear(k, d).double()


def test_identity_at_init():
    """B = 0 and m = m0 -> LoRA and DoRA reproduce the frozen layer exactly."""
    base = _base()
    x = torch.randn(4, 10, dtype=torch.double)
    for cls in (LoRALinear, DoRALinear):
        ad = cls(copy.deepcopy(base)).double()
        assert torch.allclose(ad(x), base(x), atol=1e-12), cls.__name__


def test_penalties_at_init():
    """R_anchor = 0 and R_zero = 1 (up to eps) at initialisation."""
    mods = [DoRALinear(_base(seed=s)).double() for s in range(3)]
    with torch.no_grad():
        assert float(magnitude_penalty(mods, "anchor")) < 1e-12
        assert abs(float(magnitude_penalty(mods, "zero")) - 1.0) < 1e-6


def test_forward_matches_effective_weight():
    """Fast forward path == F.linear(x, (m/||V||) V, b) after arbitrary parameter changes."""
    ad = DoRALinear(_base()).double()
    with torch.no_grad():
        ad.lora_B.normal_()
        ad.magnitude.mul_(1.3)
    x = torch.randn(5, 10, dtype=torch.double)
    assert torch.allclose(ad(x), F.linear(x, ad.effective_weight(), ad.base.bias), atol=1e-10)


def test_penalty_gradient_finite_difference():
    """Analytic penalty gradients vs central finite differences on a sample of magnitude entries."""
    mods = [DoRALinear(_base(seed=s)).double() for s in range(2)]
    with torch.no_grad():
        for m in mods:
            m.magnitude.add_(0.05 * torch.randn_like(m.magnitude))
    for kind in ("anchor", "zero"):
        for m in mods:
            m.magnitude.grad = None
        magnitude_penalty(mods, kind).backward()
        h = 1e-6
        for mi, j in [(0, 0), (0, 5), (1, 3), (1, 11)]:
            p = mods[mi].magnitude
            with torch.no_grad():
                p[j] += h
                up = float(magnitude_penalty(mods, kind))
                p[j] -= 2 * h
                dn = float(magnitude_penalty(mods, kind))
                p[j] += h
            fd = (up - dn) / (2 * h)
            assert abs(fd - float(p.grad[j])) < 1e-6 * max(1.0, abs(fd)), (kind, mi, j, fd, float(p.grad[j]))


def test_initial_magnitude_is_frozen():
    """m0 is a buffer: it receives no gradient and is unchanged by optimisation."""
    ad = DoRALinear(_base()).double()
    m0 = ad.magnitude_init.clone()
    assert "magnitude_init" not in dict(ad.named_parameters())
    opt = torch.optim.Adam([p for p in ad.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(20):
        loss = ad(torch.randn(8, 10, dtype=torch.double)).pow(2).mean() + magnitude_penalty([ad], "anchor")
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert torch.equal(ad.magnitude_init, m0)
    assert not torch.equal(ad.magnitude.detach(), m0)   # m itself did move


def test_frozen_backbone():
    ad = DoRALinear(_base())
    assert not ad.base.weight.requires_grad and not ad.base.bias.requires_grad
    trainable = {n for n, p in ad.named_parameters() if p.requires_grad}
    assert trainable == {"lora_A", "lora_B", "magnitude"}


def test_lambda_zero_reproduces_dora():
    """With lambda = 0 and matched seeds, the regularised code path reproduces standard DoRA."""
    from dora_anchor.data import Encoded
    from dora_anchor.train import RunConfig, train_one
    from transformers import AutoTokenizer
    import pandas as pd
    tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    df = pd.DataFrame({"sentence": ["a great film", "awful and dull", "not bad at all", "a waste of time"] * 8,
                       "label": [1, 0, 1, 0] * 8})
    data = Encoded(df, tok)
    dev = torch.cuda.is_available() and "cuda" or "cpu"
    res = {}
    for method in ("dora", "dora_anchor", "dora_zero"):
        cfg = RunConfig(method=method, size=len(df), lam=0.0, epochs=1, seed=7, phase="test")
        res[method] = train_one(cfg, data, data, device=dev)["history"][-1]
    for m in ("dora_anchor", "dora_zero"):
        assert abs(res[m]["train_ce"] - res["dora"]["train_ce"]) < 1e-5, (m, res[m]["train_ce"], res["dora"]["train_ce"])
        assert abs(res[m]["drift_anchor_R"] - res["dora"]["drift_anchor_R"]) < 1e-9


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"All {len(tests)} checks passed.")
