import re


def slugify(text):
    return "-".join(re.findall(r"[a-z0-9]+", text.lower()))


def title_case(text):
    return " ".join(w.capitalize() for w in text.split())
