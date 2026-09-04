from __future__ import annotations

import argparse
import json

import pandas as pd

from .core import load_config, resolve_config_path


def write_frame(frame: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reference analysis workflows")
    parser.add_argument(
        "command",
        choices=[
            "correlation",
            "trend",
            "paired-effect",
            "mask-representation",
            "edge-consistency",
            "xgboost",
            "sem",
        ],
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "correlation":
        from .statistics import correlation_by_group

        settings = config["correlation"]
        frame = pd.read_csv(resolve_config_path(config, settings["input_csv"]))
        result = correlation_by_group(
            frame,
            settings["group_columns"],
            settings["index_column"],
            settings["reference_column"],
            settings["family_columns"],
        )
        write_frame(result, resolve_config_path(config, settings["output_csv"]))

    elif args.command == "trend":
        from .trend import monthly_to_annual_mam, trend_by_group

        settings = config["trend"]
        frame = pd.read_csv(resolve_config_path(config, settings["input_csv"]))
        annual = monthly_to_annual_mam(frame, settings["value_column"], settings["group_columns"])
        result = trend_by_group(
            annual,
            settings["group_columns"],
            minimum_years=settings["minimum_years"],
        )
        write_frame(result, resolve_config_path(config, settings["output_csv"]))

    elif args.command == "paired-effect":
        from .robustness import paired_delta_r_by_group

        settings = config["paired_effect"]
        frame = pd.read_csv(resolve_config_path(config, settings["input_csv"]))
        result = paired_delta_r_by_group(
            frame,
            settings["group_columns"],
            settings["tfdi_column"],
            settings["tvdi_column"],
            settings["longitude_column"],
            settings["latitude_column"],
            tuple(settings["block_sizes_deg"]),
            settings["primary_block_size_deg"],
            settings["bootstrap_reps"],
            settings["random_state"],
        )
        write_frame(
            result.summary,
            resolve_config_path(config, settings["summary_csv"]),
        )
        write_frame(
            result.block_sensitivity,
            resolve_config_path(config, settings["block_sensitivity_csv"]),
        )

    elif args.command == "mask-representation":
        from .robustness import summarize_mask_representation

        settings = config["mask_representation"]
        frame = pd.read_csv(resolve_config_path(config, settings["input_csv"]))
        result = summarize_mask_representation(
            frame,
            settings["domain_column"],
            settings["mapped_column"],
            settings["retained_column"],
        )
        write_frame(result, resolve_config_path(config, settings["output_csv"]))

    elif args.command == "edge-consistency":
        from .robustness import audit_edge_ordering

        settings = config["edge_consistency"]
        fits = pd.read_csv(resolve_config_path(config, settings["fits_csv"]))
        points = pd.read_csv(resolve_config_path(config, settings["points_csv"]))
        result = audit_edge_ordering(
            fits,
            points,
            settings["group_columns"],
            settings["edge_column"],
            settings["vi_column"],
            settings["temperature_column"],
        )
        write_frame(result, resolve_config_path(config, settings["output_csv"]))

    elif args.command == "xgboost":
        from .xgboost_model import fit_xgboost_attribution

        settings = config["xgboost"]
        frame = pd.read_csv(resolve_config_path(config, settings["input_csv"]))
        domain_column = settings["domain_column"]
        domains = [("National", frame)] if settings["include_national"] else []
        domains.extend((str(name), group) for name, group in frame.groupby(domain_column, sort=True))
        importance_tables = []
        summaries = {}
        for domain, subset in domains:
            result = fit_xgboost_attribution(
                subset,
                settings["predictors"],
                settings["target"],
                random_state=settings["random_state"],
                search_iterations=settings["search_iterations"],
                cumulative_importance=settings["cumulative_importance"],
            )
            table = result.importance.copy()
            table.insert(0, "domain", domain)
            importance_tables.append(table)
            summaries[domain] = {
                "best_parameters": result.best_parameters,
                "cross_validation_r2": result.cross_validation_score,
                "selected_features": result.selected_features,
            }
        output = resolve_config_path(config, settings["importance_csv"])
        write_frame(pd.concat(importance_tables, ignore_index=True), output)
        summary_path = resolve_config_path(config, settings["summary_json"])
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    else:
        from .sem_model import fit_observed_variable_sem

        settings = config["sem"]
        frame = pd.read_csv(resolve_config_path(config, settings["input_csv"]))
        domain_column = settings["domain_column"]
        domains = [("National", frame)] if settings["include_national"] else []
        domains.extend((str(name), group) for name, group in frame.groupby(domain_column, sort=True))
        coefficient_tables = []
        effect_tables = []
        for domain, subset in domains:
            result = fit_observed_variable_sem(
                subset,
                settings["drivers"],
                settings["lst_column"],
                settings["sif_column"],
                settings["target_column"],
            )
            coefficients = result.coefficients.copy()
            effects = result.total_effects.copy()
            coefficients.insert(0, "domain", domain)
            effects.insert(0, "domain", domain)
            coefficient_tables.append(coefficients)
            effect_tables.append(effects)
        write_frame(pd.concat(coefficient_tables, ignore_index=True), resolve_config_path(config, settings["coefficients_csv"]))
        write_frame(pd.concat(effect_tables, ignore_index=True), resolve_config_path(config, settings["effects_csv"]))


if __name__ == "__main__":
    main()
