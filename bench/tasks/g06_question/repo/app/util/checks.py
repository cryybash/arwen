import re

_ADDR_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I)
_PHONE_RE = re.compile(r"^\+?[0-9 ()-]{7,}$")


def check_addr(value):
    return bool(_ADDR_RE.match(value))


def check_phone(value):
    return bool(_PHONE_RE.match(value))
