"""Measure qwen3:14b VRAM and speed across context sizes and KV-cache settings.

Starts a private `ollama serve` on 127.0.0.1:11535 per configuration (no sudo, the
system service is left alone) and writes bench/results/llm_<stamp>.json.

  python -m bench.measure_llm            # full matrix
  python -m bench.measure_llm --quick    # 20k only
"""

import argparse
import json
import os
import random
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import requests

PORT = 11535  # 11435 is taken by ollama-fwd.socket on this machine
URL = f"http://127.0.0.1:{PORT}"
OUT = Path(__file__).resolve().parent / "results"
MODEL = "qwen3:14b"


def vram_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip().splitlines()[0])


def port_open() -> bool:
    try:
        requests.get(URL, timeout=1)
        return True
    except requests.RequestException:
        return False


def start_server(env_extra: dict) -> subprocess.Popen:
    if port_open():
        raise RuntimeError(f"something is already serving on {URL}")
    env = {**os.environ, "OLLAMA_HOST": f"127.0.0.1:{PORT}", "OLLAMA_MODELS": "/var/lib/ollama",
           "OLLAMA_NOPRUNE": "1", "OLLAMA_KEEP_ALIVE": "-1", **env_extra}
    proc = subprocess.Popen(["ollama", "serve"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    for _ in range(100):
        if proc.poll() is not None:
            raise RuntimeError("private ollama exited at startup")
        if port_open():
            return proc
        time.sleep(0.2)
    stop_server(proc)
    raise RuntimeError("private ollama did not start")


def stop_server(proc: subprocess.Popen) -> None:
    """Kill the server and its runner children, then wait until the port and VRAM are released."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass
    for _ in range(100):
        if not port_open():
            break
        time.sleep(0.2)
    else:
        raise RuntimeError("private ollama still serving after stop")
    time.sleep(3)


def filler(n_words: int, seed: int) -> str:
    rnd = random.Random(seed)
    words = ["config", "parser", "token", "buffer", "socket", "thread", "lambda", "vector", "schema", "module",
             "cache", "kernel", "stream", "commit", "branch", "deploy", "render", "widget", "matrix", "signal"]
    return " ".join(rnd.choice(words) for _ in range(n_words))


def generate(model: str, prompt: str, num_ctx: int, num_predict: int = 200) -> dict:
    payload = {"model": model, "prompt": prompt, "stream": True, "think": False, "raw": False,
               "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0}}
    t0 = time.monotonic()
    ttft = None
    final = {}
    with requests.post(f"{URL}/api/generate", json=payload, stream=True, timeout=900) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            if ttft is None and chunk.get("response"):
                ttft = time.monotonic() - t0
            if chunk.get("done"):
                final = chunk
    ns = 1e9
    return {
        "ttft_s": round(ttft or 0, 3),
        "total_s": round(time.monotonic() - t0, 2),
        "load_s": round(final.get("load_duration", 0) / ns, 2),
        "prompt_tokens": final.get("prompt_eval_count", 0),
        "prompt_tps": round(final.get("prompt_eval_count", 0) / max(final.get("prompt_eval_duration", 1) / ns, 1e-9), 1),
        "eval_tokens": final.get("eval_count", 0),
        "eval_tps": round(final.get("eval_count", 0) / max(final.get("eval_duration", 1) / ns, 1e-9), 1),
    }


def ps() -> list[dict]:
    return requests.get(f"{URL}/api/ps", timeout=5).json().get("models", [])


def measure_config(model: str, num_ctx: int, fa: str, kv: str, idle_mib: int) -> dict:
    env = {"OLLAMA_FLASH_ATTENTION": fa, "OLLAMA_KV_CACHE_TYPE": kv, "OLLAMA_NUM_PARALLEL": "1",
           "OLLAMA_MAX_LOADED_MODELS": "1"}
    proc = start_server(env)
    try:
        cold = generate(model, "Reply with one word: ready.", num_ctx, num_predict=4)
        loaded = ps()
        vram = vram_used_mib()
        prompt_a = "Summarise these notes in two sentences.\n" + filler(3000, seed=num_ctx)
        fresh = generate(model, prompt_a, num_ctx)
        reuse = generate(model, prompt_a + "\nAlso list three keywords.", num_ctx)
        m = loaded[0] if loaded else {}
        return {
            "model": model, "num_ctx": num_ctx, "flash_attention": fa, "kv_cache": kv,
            "vram_total_used_mib": vram, "vram_model_mib": vram - idle_mib,
            "ps_size_mib": round(m.get("size", 0) / 2**20), "ps_size_vram_mib": round(m.get("size_vram", 0) / 2**20),
            "fully_on_gpu": m.get("size", 0) == m.get("size_vram", -1),
            "cold_load_s": cold["load_s"], "fresh_prompt": fresh, "prefix_reuse": reuse,
        }
    finally:
        stop_server(proc)


def measure_router(idle_mib: int) -> dict:
    env = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_NUM_PARALLEL": "1",
           "OLLAMA_MAX_LOADED_MODELS": "2"}
    proc = start_server(env)
    try:
        generate(MODEL, "Reply with one word: ready.", 20480, num_predict=4)
        router = generate("llama3.2:latest", "Reply with one word: ready.", 8192, num_predict=4)
        loaded = ps()
        vram = vram_used_mib()
        speed = generate("llama3.2:latest", "Classify: 'fix the failing test in parser.py'. Answer task or chat.\n" + filler(800, 1), 8192, 20)
        return {"models": [{"name": m["name"], "size_mib": round(m["size"] / 2**20), "size_vram_mib": round(m["size_vram"] / 2**20)} for m in loaded],
                "vram_total_used_mib": vram, "vram_models_mib": vram - idle_mib, "router_load_s": router["load_s"], "router_speed": speed}
    finally:
        stop_server(proc)


def measure_big(model: str, num_ctx: int, idle_mib: int) -> dict:
    env = {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0", "OLLAMA_NUM_PARALLEL": "1",
           "OLLAMA_MAX_LOADED_MODELS": "1"}
    proc = start_server(env)
    try:
        cold = generate(model, "Reply with one word: ready.", num_ctx, num_predict=4)
        loaded = ps()
        vram = vram_used_mib()
        fresh = generate(model, "Summarise these notes in two sentences.\n" + filler(3000, 99), num_ctx)
        m = loaded[0] if loaded else {}
        return {"model": model, "num_ctx": num_ctx, "vram_total_used_mib": vram,
                "ps_size_mib": round(m.get("size", 0) / 2**20), "ps_size_vram_mib": round(m.get("size_vram", 0) / 2**20),
                "cold_load_s": cold["load_s"], "fresh_prompt": fresh}
    finally:
        stop_server(proc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--big-model", default="hf.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF:Q4_K_M")
    args = ap.parse_args()

    sys_loaded = requests.get("http://localhost:11434/api/ps", timeout=5).json().get("models", [])
    if sys_loaded:
        raise SystemExit(f"System ollama has models loaded ({[m['name'] for m in sys_loaded]}); unload them first.")
    idle = vram_used_mib()
    print(f"idle VRAM: {idle} MiB", flush=True)

    ctxs = [20480] if args.quick else [12288, 16384, 20480, 32768]
    kv_modes = [("0", "f16"), ("1", "f16"), ("1", "q8_0")]
    results = {"idle_vram_mib": idle, "gpu_total_mib": 16303, "configs": []}
    for ctx in ctxs:
        for fa, kv in kv_modes:
            r = measure_config(MODEL, ctx, fa, kv, idle)
            results["configs"].append(r)
            print(f"ctx={ctx:>5} fa={fa} kv={kv:<5} vram={r['vram_model_mib']:>6} MiB gpu={r['fully_on_gpu']} "
                  f"prompt={r['fresh_prompt']['prompt_tps']} t/s gen={r['fresh_prompt']['eval_tps']} t/s "
                  f"ttft={r['fresh_prompt']['ttft_s']}s reuse_ttft={r['prefix_reuse']['ttft_s']}s", flush=True)
    if not args.quick:
        results["router"] = measure_router(idle)
        print("router:", json.dumps(results["router"]), flush=True)
        results["big_model"] = measure_big(args.big_model, 16384, idle)
        print("big:", json.dumps(results["big_model"]), flush=True)

    OUT.mkdir(exist_ok=True)
    path = OUT / f"llm_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
