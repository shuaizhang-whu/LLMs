"""Matched higher-compression points for AA-SVD and GFWSVD."""
import argparse
import json
from pathlib import Path
import time

import compare_llama7b as paired
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("method", choices=["aa_svd", "gfwsvd"])
    parser.add_argument("removal", type=int, choices=[40, 60])
    parser.add_argument("--independent-fisher", action="store_true")
    args = parser.parse_args()
    root = args.root
    work = root / "higher_ratios" / f"c{args.removal}"
    dest = work / "formal" / args.method
    dest.mkdir(parents=True, exist_ok=True)
    paired.KEEP = 1 - args.removal / 100
    protocol = json.loads((root / "protocol.json").read_text())
    paired.write_json(dest / "protocol.json", {"parent_protocol": str(root / "protocol.json"),
                      "calibration_sha256": protocol["calibration_sha256"], "test_sha256": protocol["test_sha256"],
                      "keep": paired.KEEP, "method": args.method, "independent_fisher": args.independent_fisher})
    if args.method == "aa_svd" or args.independent_fisher:
        paired.run_method(args.method, work, False)
        return
    # The full-rank dense Fisher fit is independent of the retained rank.
    # The saved unwhitened factors retain singular-value order.
    source = root / "formal/gfwsvd/model.pt"
    print(f"Waiting for the common GFWSVD decomposition: {source}", flush=True)
    while not source.exists():
        if (root / "formal.exit").exists():
            raise RuntimeError("GFWSVD exited before writing its decomposition")
        time.sleep(15)
    payload = torch.load(str(source), map_location="cpu", weights_only=True, mmap=True)
    model = paired.AutoModelForCausalLM.from_pretrained(paired.MODEL, torch_dtype=torch.float16,
                    attn_implementation="sdpa", low_cpu_mem_usage=True, local_files_only=True).eval()
    ranks = {}
    dense = retained = 0
    for i, block in enumerate(model.model.layers):
        for name in paired.PROJECTIONS:
            original = block.get_submodule(name)
            rank = paired.rank_for(original.weight)
            prefix = f"model.layers.{i}.{name}"
            left = payload["state_dict"][prefix + ".u_proj.weight"][:, :rank]
            right = payload["state_dict"][prefix + ".v_proj.weight"][:rank]
            assert left.shape[1] == right.shape[0] == rank
            paired.fr.replace_linear_with_factorized(block, name, left, right, original.bias, "cpu", torch.float16)
            dense += original.weight.numel()
            retained += left.numel() + right.numel()
            ranks[name] = rank
    # Carry over every uncompressed parameter as well, including BF16-rounded norms and embeddings.
    with torch.no_grad():
        for key, param in model.named_parameters():
            saved = payload["state_dict"][key]
            if saved.shape == param.shape:
                param.copy_(saved)
    tmp = dest / "model.tmp"
    torch.save(dict(config=payload["config"], ranks_per_block=ranks, factor_class=payload["factor_class"],
                    state_dict=model.state_dict()), tmp)
    tmp.replace(dest / "model.pt")
    windows = torch.load(root / "wt2_tokens.pt", weights_only=True)["test"]
    ppl, count = paired.perplexity(model, windows)
    result = dict(method=args.method, wt2_ppl=ppl, test_predictions=count, original_linear=dense,
                  factor_params=retained, total_params=sum(p.numel() for p in model.parameters()),
                  compressed_matrices=len(model.model.layers)*len(ranks), source_decomposition=str(source))
    paired.write_json(dest / "metrics.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
