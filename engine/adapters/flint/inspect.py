"""python -m engine.adapters.flint.inspect --config configs/flint.yaml"""

import argparse

from engine.adapters.flint.spec import spec_from_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/flint.yaml")
    args = ap.parse_args()
    s = spec_from_config(args.config)
    for k, v in s.summary().items():
        print(f"{k:32s} {v}")
    print("\nlayer map (D=dense MLP, M=MoE; f=full attention, s=sliding):")
    row = []
    for l in range(s.num_layers):
        kind = "D" if l in s.dense_layers else "M"
        att = "f" if s.layer_types[l] == "full_attention" else "s"
        row.append(f"{l:2d}:{kind}{att}")
    for i in range(0, len(row), 10):
        print("  " + "  ".join(row[i : i + 10]))


if __name__ == "__main__":
    main()
