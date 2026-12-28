"""Unit checks of the DER-like refactor (no data, no Flower runtime): python scripts/test_der_branch.py"""
import io, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.client.StepExpansionPolicy import StepExpansionPolicy
from src.model.Models import FCLModel
from src.model.layers.FeatureTranslator import FeatureTranslator
from src.model.layers.PrototypeClassifier import PrototypeClassifier
from src.utils.losses.RetentionLosses import old_margin_loss, block_aux_loss

torch.manual_seed(0)

def test_frozen_blocks_never_change():
    m = FCLModel(6, 64, der_block_dim=16)
    m.der_branch.add_module(); x = torch.randn(8, 6, 60)
    m.eval(); before = m.der_branch(x)[0].clone()
    m.der_branch.add_module(); m.train()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=1e-1)
    for _ in range(3):
        loss = sum(z.pow(2).mean() for z in m.der_branch(x)); opt.zero_grad(); loss.backward(); opt.step()
    m.eval(); after = m.der_branch(x)[0]
    assert torch.equal(before, after), "frozen block changed"
    assert not any(p.requires_grad for p in m.der_branch.extractors[0].parameters())

def test_ownership_and_weights():
    c = PrototypeClassifier(4); c._expand(3)
    c.update_from_global(torch.eye(4)[:3] + 0.1, torch.arange(3))
    j = c.add_local_block(2); c.set_local_prototypes(j, torch.tensor([0, 1]), torch.eye(2))
    c.shared_weight = 0.0
    h, z = torch.randn(5, 4), [torch.randn(5, 2)]
    lg = c(h, z)
    # class 2 owns no local block -> falls back to the shared block at full weight
    assert torch.isfinite(lg).all() and (lg[:, 2] > -c.scale).all()
    c2 = PrototypeClassifier(4); c2._expand(3); c2.update_from_global(torch.eye(4)[:3], torch.arange(3))
    assert torch.allclose(c2(h), c2(h, None))  # no local blocks: identical to the old classifier

def test_translator():
    ft = FeatureTranslator(4, ridge=1e-3, max_rel_shift=0)
    a = torch.randn(500, 4); R = torch.randn(4, 4) * 0.1; b = torch.randn(4) * 0.1
    ft.update(a, a + a @ R.t() + b)
    assert ft.solve()
    p = torch.randn(3, 4)
    assert torch.allclose(ft.translate(p), p + p @ R.t() + b, atol=1e-2)
    assert torch.equal(FeatureTranslator(4).translate(p), p), "no data -> identity"
    # federated: pooling additive stats == centralised fit
    f1, f2, fc = (FeatureTranslator(4, ridge=1.0) for _ in range(3))
    x1, x2 = torch.randn(100, 4), torch.randn(120, 4); y1, y2 = x1 * 1.1, x2 * 0.9
    f1.update(x1, y1); f2.update(x2, y2); fc.update(torch.cat([x1, x2]), torch.cat([y1, y2]))
    f1.solve(f1.stats.merge(f2.stats)); fc.solve()
    assert torch.allclose(f1.R, fc.R, atol=1e-5)

def test_policy():
    pol = StepExpansionPolicy(max_modules=2, base_width=32, max_width_mult=2.0)
    d = lambda **k: pol.decide(**{**dict(num_modules=0, newest_step=None, step_id=0, num_unowned_local_classes=3), **k})
    assert d().reason == "first_module" and d().expand
    assert d(num_unowned_local_classes=0).reason == "no_novelty"
    assert d(num_modules=1, newest_step=0, step_id=0).reason == "same_step"
    assert d(num_modules=1, newest_step=0, step_id=1).reason == "new_step"
    assert d(num_modules=2, newest_step=1, step_id=2).reason == "budget_exhausted"
    assert d(num_modules=1, newest_step=0, step_id=1, interference=1.0).width == 64

def test_state_roundtrip():
    m = FCLModel(6, 64, der_block_dim=16)
    m.der_branch.add_module(); m.der_branch.add_module(24); m.classifier._expand(2); m.classifier.add_local_block(16)
    snap = m.der_branch.export_state(); torch.save(snap, io.BytesIO())
    m2 = FCLModel(6, 64, der_block_dim=16)
    m2.der_branch.load_state(snap)
    x = torch.randn(2, 6, 60); m.eval(); m2.eval()
    for a, b in zip(m.der_branch(x), m2.der_branch(x)): assert torch.allclose(a, b)
    torch.save(m.classifier, io.BytesIO())

def test_losses():
    lg = torch.tensor([[5.0, 4.9, 0.0]]); y = torch.tensor([0])
    assert old_margin_loss(lg, y, [1], 1.0) > 0 and old_margin_loss(lg, y, [2], 1.0) == 0
    head = torch.nn.Linear(4, 2); z = torch.randn(6, 4)
    assert block_aux_loss(z, torch.tensor([3, 4, 3, 4, 3, 4]), head, [3, 4]).isfinite()

class _Msg:
    def __init__(self, content): self.content = content
    def has_content(self): return True

def test_global_blocks_ownership_and_arrays():
    m = FCLModel(6, 64, der_block_dim=16)
    m.classifier._expand(3); m.classifier.update_from_global(torch.randn(3, 64), torch.arange(3))
    m.load_global_der_topology([16])
    assert m.classifier.global_dims == [16] and "global_der.0.conv1.weight" in m.get_global_arrays()
    # only class 2 has a prototype in the global block -> classes 0,1 do not score on it
    m.classifier.set_global_block_prototypes(0, torch.randn(1, 16), torch.tensor([2]))
    x = torch.randn(4, 6, 60); m.eval()
    with_g = m.predict_logits(x)
    m.classifier.global_weight = 0.0
    assert torch.allclose(with_g[:, :2], m.predict_logits(x)[:, :2]), "unowned classes must ignore the block"
    # topology change keeps matching blocks, drops extras, state dict round trip
    m2 = FCLModel(6, 64, der_block_dim=16)
    m2.classifier._expand(3); m2.load_global_der_topology([16]); m2.set_global_arrays(m.get_global_arrays())
    m2.load_global_der_topology([]); assert m2.classifier.global_dims == [] and len(m2.global_der) == 0

def test_der_incorporation_state():
    from src.server.DerIncorporation import DerIncorporationState
    st = DerIncorporationState(quorum=0.5, monitor_rounds=2, degrade_tolerance=0.05, baseline_window=2)
    st._acc_hist.extend([0.6, 0.6])
    buf = io.BytesIO(); torch.save({"width": 8, "state": {"w": torch.zeros(1)}}, buf)
    vote = lambda v, voter=1.0: _Msg({"metrics": {"der_vote": v, "der_voter": voter}})
    st.pending = {"partition_id": 0, "bytes": buf.getvalue(), "quality": 1.0}
    st._tally([vote(0.0, 0.0), vote(1.0), vote(0.0)])          # 1 of 2 voters: quorum 0.5 met
    assert st.topology == [8] and st._signal == "accepted"
    st._monitor(0.3); st._monitor(0.3)                           # accuracy collapses -> revert
    assert st.topology == [] and st.n_reverted == 1 and st._signal == "reverted"
    st.pending = {"partition_id": 0, "bytes": buf.getvalue(), "quality": 1.0}
    st._tally([vote(0.0), vote(0.0)]); assert st.topology == [] and st._signal == "rejected"
    st.pending = {"partition_id": 0, "bytes": buf.getvalue(), "quality": 1.0}
    st._tally([vote(1.0), vote(1.0)]); st._monitor(0.6); st._monitor(0.62)
    assert st.topology == [8] and st._signal == "confirmed"
    st._gsum.append  # per-block statistics: absorbed sums become count-weighted means
    st._gsum[0][3] = torch.tensor([2.0, 4.0]).double(); st._gcnt[0][3] = 2.0
    mu, ids = st.block_prototypes()[0]; assert ids.tolist() == [3] and torch.allclose(mu[0].float(), torch.tensor([1.0, 2.0]))

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f(); print("ok", n)
