from pathlib import Path

p = Path("app.py")
p.write_text(p.read_text().replace("fromat_name", "format_name"))
