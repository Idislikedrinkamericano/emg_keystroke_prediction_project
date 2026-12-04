"""Synthetic CPU checks; these do not reproduce dataset CER measurements.

Run from the repository root: python -m scripts.verify_models
Requires the model dependencies listed in requirements.txt (KenLM is not needed).
"""
import ast
import importlib.util
import json
import math
from pathlib import Path
import warnings

import torch
from omegaconf import OmegaConf
from torch.optim.lr_scheduler import _LRScheduler

from emg2qwerty.data import LabelData
from emg2qwerty.lightning import LSTMCTCModule, TDSConvCTCModule
from emg2qwerty.matched_schedule import ReferenceEpochLR
from emg2qwerty.metrics import CharacterErrorRates


def main():
    torch.manual_seed(1501)
    torch.set_num_threads(2)
    optimizer_config = OmegaConf.create({"_target_": "torch.optim.Adam", "lr": .001})
    scheduler_config = OmegaConf.create({"scheduler": {
        "_target_": "emg2qwerty.matched_schedule.ReferenceEpochLR",
        "updates_per_reference_epoch": 120, "reference_epochs": 40,
        "warmup_epochs": 10, "warmup_start_lr": 1e-8, "eta_min": 1e-6}, "interval": "step"})
    decoder_config = OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"})
    result = {"scope": "Synthetic CPU model/CTC checks, not held-out dataset re-evaluation", "models": {}}
    variants = [
        ("tds", TDSConvCTCModule, {"block_channels": [24]*4, "kernel_width": 32}),
        ("bilstm", LSTMCTCModule, {"hidden_size": 256, "num_layers": 2, "bidirectional": True}),
        ("unidirectional", LSTMCTCModule, {"hidden_size": 256, "num_layers": 2, "bidirectional": False}),
    ]
    for name, cls, settings in variants:
        model = cls(in_features=528, mlp_features=[384], optimizer=optimizer_config,
                    lr_scheduler=scheduler_config, decoder=decoder_config, **settings).eval()
        inputs = torch.randn(160, 2, 2, 16, 33)
        lengths = torch.tensor([160, 150])
        emissions = model._forward_batch(inputs, lengths)
        emission_lengths = lengths - (inputs.shape[0] - emissions.shape[0])
        targets = torch.tensor([[1, 2, 3], [3, 2, 1]])
        loss = model.ctc_loss(emissions, targets, emission_lengths, torch.tensor([3, 3]))
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if name == "bilstm":
            with torch.no_grad():
                standalone = model._forward_batch(inputs[:150, 1:2], torch.tensor([150]))
            assert torch.allclose(emissions[:150, 1:2], standalone, atol=1e-5, rtol=1e-4)
            result["bilstm_padding_invariance"] = True
        result["models"][name] = {"parameters": sum(p.numel() for p in model.parameters()),
                                   "output_shape": list(emissions.shape), "finite_loss": float(loss.detach()),
                                   "finite_gradients": True}

    metric = CharacterErrorRates()
    metric.update(prediction=LabelData(""), target=LabelData("abc"))
    errors = metric.compute()
    assert errors["CER"] == errors["IER"] == 100.0 and errors["DER"] == 0.0
    result["raw_IER_is_reference_deletion"] = True

    # Load the exact installed Bolts scheduler class without importing unrelated
    # optional vision models from the package's __init__. No implementation stubs.
    spec = importlib.util.find_spec("pl_bolts")
    path = Path(spec.origin).parent / "optimizers/lr_scheduler.py"
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LinearWarmupCosineAnnealingLR")
    node.decorator_list = []  # Remove only the stability-warning decorator.
    namespace = {"math": math, "warnings": warnings, "List": list,
                 "Optimizer": torch.optim.Optimizer, "_LRScheduler": _LRScheduler}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    p1, p2 = torch.nn.Parameter(torch.ones(1)), torch.nn.Parameter(torch.ones(1))
    opt1, opt2 = torch.optim.Adam([p1], lr=.001), torch.optim.Adam([p2], lr=.001)
    baseline = namespace["LinearWarmupCosineAnnealingLR"](opt1, warmup_epochs=10, max_epochs=40, warmup_start_lr=1e-8, eta_min=1e-6)
    matched = ReferenceEpochLR(opt2, 120, 40, 10, 1e-8, 1e-6)
    max_difference = 0.0
    for update in range(4800):
        difference = abs(opt1.param_groups[0]["lr"] - opt2.param_groups[0]["lr"])
        max_difference = max(max_difference, difference)
        assert difference < 1e-12, (update, difference)
        opt1.step(); opt2.step(); matched.step()
        if (update + 1) % 120 == 0:
            baseline.step()
    result["lr_schedule"] = {"updates_compared": 4800, "max_absolute_difference": max_difference,
                              "reference": "lightning-bolts 0.7.0 LinearWarmupCosineAnnealingLR"}
    output = Path(__file__).resolve().parents[1] / "results/submission_audit/model_checks.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
