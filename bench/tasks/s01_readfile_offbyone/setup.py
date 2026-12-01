from pathlib import Path

p = Path("tools.py")
src = p.read_text()
assert "s = max(0, start_line - 1)" in src
p.write_text(src.replace("s = max(0, start_line - 1)", "s = max(0, start_line)"))
