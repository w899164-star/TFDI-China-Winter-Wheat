from __future__ import annotations

import argparse

import pandas as pd

from .core import calculate_index, fit_all_edges, load_config, resolve_config_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Five-DAU edge-fitting reference implementation")
    parser.add_argument("command", choices=["fit-edges", "calculate-index"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    samples_path = resolve_config_path(config, config["inputs"]["samples_csv"])
    edges_path = resolve_config_path(config, config["outputs"]["edges_csv"])
    index_path = resolve_config_path(config, config["outputs"]["index_csv"])
    samples = pd.read_csv(samples_path)

    if args.command == "fit-edges":
        result = fit_all_edges(samples, config["analysis"])
        edges_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(edges_path, index=False)
        print(f"Wrote {len(result)} fitted edge records to {edges_path}")
    else:
        edges = pd.read_csv(edges_path)
        result = calculate_index(samples, edges, config["analysis"])
        index_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(index_path, index=False)
        print(f"Wrote {len(result)} calculated index records to {index_path}")


if __name__ == "__main__":
    main()
