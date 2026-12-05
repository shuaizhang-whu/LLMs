"""Matched SAES-SVD v3 Alpaca calibration and WikiText-2 evaluation."""
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch

saes_root = Path(__file__).resolve().parents[2] / "SAES-SVD"
sys.path.insert(0, str(saes_root))
spec = importlib.util.spec_from_file_location("saes_v3", saes_root / "SAES-SVD_v3.py")
saes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(saes)

import rebuttal_followup as followup
from rebuttal_followup import paired


def main(root):
    dest = root / "followup/saes_alpaca_to_wt2"
    dest.mkdir(parents=True, exist_ok=True)
    reference = json.loads((root / "followup/alpaca_to_wt2/protocol.json").read_text())
    torch.manual_seed(reference["seed"])
    torch.set_num_threads(8)
    calibration, offsets = followup.alpaca_calibration()
    test = torch.load(root / "wt2_tokens.pt", weights_only=True)["test"]
    assert offsets == reference["train_offsets"]
    assert followup.digest(calibration) == reference["calibration_sha256"]
    assert followup.digest(test) == reference["test_sha256"]
    options = {k: reference["options"][k] for k in ("eps", "rho", "alpha_min", "alpha_max")}
    paired.write_json(dest / "protocol.json", dict(reference, version="SAES-SVD v3", options=options))
    model = followup.load_model(paired.MODEL)
    loader = [{"input_ids": x[None], "attention_mask": torch.ones_like(x[None])} for x in calibration]
    start = time.monotonic()
    stats = saes.saes_svd_v3_compress_layerwise(str(paired.MODEL), model, loader, reference["keep"], "cuda:0", **options)
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    torch.save(stats, dest / "compression_details.pt")
    for block in model.model.layers:
        for name in paired.PROJECTIONS:
            layer = block.get_submodule(name)
            m, n = layer.out_features, layer.in_features
            assert layer.rank == int(reference["keep"] * m * n / (m + n))
    model.cpu().half()
    temporary = dest / "model.tmp"
    torch.save({"config": model.config.to_dict(), "state_dict": model.state_dict(),
                "ranks_per_block": {name: model.model.layers[0].get_submodule(name).rank for name in paired.PROJECTIONS},
                "factor_class": "SAES-SVD_v3.FactorizedLinear"}, temporary)
    temporary.replace(dest / "model.pt")
    ppl, count = paired.perplexity(model, test)
    result = dict(method="SAES-SVD v3", wt2_ppl=ppl, test_predictions=count, compression_seconds=seconds)
    paired.write_json(dest / "metrics.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
