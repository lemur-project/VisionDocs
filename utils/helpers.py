"""Configuration helpers for encoder adaptation."""
import yaml

def load_experiment_config(experiment_id, yaml_path="experiment_configs.yaml"):
    with open(yaml_path, "r") as file:
        config = yaml.safe_load(file)

    experiments = config.get("experiments", {})
    experiment = experiments.get(experiment_id)

    if experiment is None:
        raise ValueError(f"Invalid experiment number: {experiment_id}. Available: {list(experiments.keys())}")

    return experiment


def load_parameters_config(yaml_path="experiment_configs.yaml"):
    with open(yaml_path, "r") as file:
        config = yaml.safe_load(file)

    parameters_config = config.get("parameters", {})
    if not parameters_config:
        raise ValueError("No parameters configuration found in the YAML file.")
    return parameters_config

