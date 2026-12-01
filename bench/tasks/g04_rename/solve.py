from pathlib import Path

for p in Path(".").glob("*.py"):
    p.write_text(p.read_text().replace("get_usr", "get_user"))
