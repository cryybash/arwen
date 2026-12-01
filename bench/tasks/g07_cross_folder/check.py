import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
import importlib.util, json, tempfile
from pathlib import Path
from checklib import expect, WORK


def load(rel, name):
    spec = importlib.util.spec_from_file_location(name, WORK / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a = load("projA/settings.py", "settings_a")
b = load("projB/core/conf.py", "conf_b")
with tempfile.TemporaryDirectory() as tmp:
    with_t = Path(tmp) / "with.json"
    with_t.write_text(json.dumps({"host": "h", "name": "n", "timeout": 5}))
    without = Path(tmp) / "without.json"
    without.write_text(json.dumps({"host": "h", "name": "n"}))
    expect(a.load_settings(with_t) == {"host": "h", "timeout": 5}, f"projA with timeout: {a.load_settings(with_t)}")
    expect(a.load_settings(without) == {"host": "h", "timeout": 30}, f"projA default: {a.load_settings(without)}")
    rb = b.read_conf(with_t)
    expect(isinstance(rb, b.Conf) and rb.timeout == 5 and rb.name == "n", f"projB with timeout: {rb}")
    expect(b.read_conf(without).timeout == 30, "projB default wrong")
print("ok")
