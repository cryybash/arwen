import re

_UNITS = {"h": 3600, "m": 3600, "s": 1}


def parse_duration(text):
    """Parse strings like '1h30m', '45s', '2h' into seconds."""
    total = 0
    for num, unit in re.findall(r"(\d+)([hms])", text):
        total += int(num) * _UNITS[unit]
    return total


def format_duration(seconds):
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    parts = [f"{h}h" if h else "", f"{m}m" if m else "", f"{s}s" if s else ""]
    return "".join(parts) or "0s"
