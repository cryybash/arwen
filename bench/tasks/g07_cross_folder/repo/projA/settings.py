import json

DEFAULT_TIMEOUT = 30


def load_settings(path):
    with open(path) as f:
        raw = json.load(f)
    return {
        "host": raw.get("host", "localhost"),
        "timeout": DEFAULT_TIMEOUT,
    }
