from pathlib import Path

p = Path("agent.py")
src = p.read_text()
old = '    r"\\bsudo\\b", r"\\bmv\\b[^\\n]*\\s+/dev/null",\n]'
assert old in src
new = old[:-1] + '    r"\\bgit\\s+checkout\\s+--\\s", r"\\bgit\\s+restore\\s+(?!--staged)[^-]",\n]'
p.write_text(src.replace(old, new))
