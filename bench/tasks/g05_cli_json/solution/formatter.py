import json


def format_table(items):
    width = max(len(name) for name, _ in items)
    lines = [f"{'NAME'.ljust(width)}  QTY"]
    for name, qty in items:
        lines.append(f"{name.ljust(width)}  {qty}")
    return "\n".join(lines)


def format_json(items):
    return json.dumps([{"name": name, "qty": qty} for name, qty in items])
