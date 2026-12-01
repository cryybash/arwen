from pathlib import Path

p = Path("tools.py")
p.write_text(p.read_text().replace("s = max(0, start_line)", "s = max(0, start_line - 1)"))
