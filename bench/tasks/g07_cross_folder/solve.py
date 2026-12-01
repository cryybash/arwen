from pathlib import Path

a = Path("projA/settings.py")
a.write_text(a.read_text().replace('"timeout": DEFAULT_TIMEOUT,', '"timeout": raw.get("timeout", DEFAULT_TIMEOUT),'))
b = Path("projB/core/conf.py")
b.write_text(b.read_text().replace("timeout=30)", 'timeout=data.get("timeout", 30))'))
