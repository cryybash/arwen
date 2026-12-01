from pathlib import Path

p = Path("agent.py")
src = p.read_text()
anchor = '    elif command == "/scan":'
assert anchor in src
src = src.replace(anchor, '    elif command == "/pwd":\n        console.print(f"[dim]{WORK_DIR}[/dim]")\n        return True\n\n' + anchor, 1)
help_anchor = '"  /context          Show message counts & token estimate\\n"'
assert help_anchor in src
src = src.replace(help_anchor, help_anchor + '\n            "  /pwd              Show the working directory\\n"', 1)
p.write_text(src)
