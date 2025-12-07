import yaml

def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_all_configs():
    models_cfg = load_yaml("config/models.yaml")
    eval_cfg = load_yaml("config/evaluation.yaml")
    paths_cfg = load_yaml("config/paths.yaml")
    return models_cfg, eval_cfg, paths_cfg
