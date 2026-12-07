"""Follow-up diagnostic after the pre-registered pause (see PROTOCOL_DEVIATIONS.md): checks that a rescaled
lambda grid makes the anchoring penalty active and that the highest search learning rate increases drift."""
from common import RESULTS, append, load_data
from dora_anchor.train import RunConfig, train_one

splits, train, dev, _ = load_data()
cfgs = [RunConfig("dora", 500, lr=5e-4, epochs=3, seed=42, phase="diagnostic2")]
cfgs += [RunConfig(m, 500, lr=lr, lam=1000, epochs=3, seed=42, phase="diagnostic2")
         for lr in (2e-4, 5e-4) for m in ("dora_anchor", "dora_zero")]
for c in cfgs:
    print(f"== {c.key()}")
    r = train_one(c, train[500], dev, verbose=True)
    append(f"{RESULTS}/diagnostic.jsonl", r)
