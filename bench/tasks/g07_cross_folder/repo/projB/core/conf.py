import json
from dataclasses import dataclass


@dataclass
class Conf:
    name: str
    timeout: int


def read_conf(path):
    data = json.load(open(path))
    return Conf(name=data["name"], timeout=30)
