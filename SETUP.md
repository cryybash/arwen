# Arwen — Setup Guide

Arwen is a separate program from your editor and from Ollama. This guide sets
up the pieces in order: a model, Arwen, and optionally a remote GPU box.

## 1. Install a model (Ollama)

Arwen ships no model. Install [Ollama](https://ollama.com/download) and pull
any model you like; models with native tool calling work best.

```bash
# Linux example (see ollama.com for macOS/Windows)
curl -fsSL https://ollama.com/install.sh | sh
sudo systemctl enable --now ollama

# Any model that fits your machine, e.g.
ollama pull qwen3:14b
ollama list                    # what is installed
```

The built-in suggestion (`qwen36-35b-a3b-heretic:latest`, a 34.7B MoE with
native tools, thinking and vision, ~22 GB at Q4_K_M) is only a suggestion. If
it is not installed, Arwen does **not** download it and starts with no model
until you pick one with `/model`.

## 2. Install Arwen

```bash
git clone https://github.com/cryybash/arwen.git
cd arwen
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Make `arwen` available everywhere

```bash
chmod +x ./arwen
mkdir -p ~/.local/bin
ln -sf "$PWD/arwen" ~/.local/bin/arwen
```

Make sure `~/.local/bin` is on `PATH`. Then:

```bash
arwen                    # the current directory
arwen ~/myproject        # a specific directory
```

## 4. Pick your model

```bash
arwen
/model                   # list every local Ollama model
/model qwen3             # switch (saved in ~/.config/arwen/config.json)
/model default           # back to the built-in suggestion
```

Precedence: `ARWEN_MODEL` env → saved config → built-in suggestion.

If nothing is available, Arwen still starts and says she has no model; she
will not answer a turn until you pull one and select it. Inside Void she shows
as `no model` and receives no buffer text.

## 5. (Optional) Connect 9router

Arwen can also use models behind an OpenAI-compatible
[9router](https://9router.com) gateway. Cloud models are opt-in and clearly
flagged; the local model stays the fallback.

```bash
# Inside Arwen:
/9router url http://localhost:20128     # if not the default
/9router key                            # hidden prompt, stored 0600
/9router test                           # list what the key reaches
/model                                  # both pools now listed
```

---

## Remote Ollama (laptop → GPU box)

Run Arwen where your code is, and inference on a machine with the GPU. All
tools (file I/O, shell, grep, …) execute where Arwen runs; only LLM calls go
over the network.

### On the Ollama host

```bash
# Ollama must listen on more than loopback for a remote client
sudo systemctl edit ollama
```

Add:

```ini
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
```

Then restart and verify:

```bash
sudo systemctl restart ollama
curl http://localhost:11434/            # "Ollama is running"
ollama list                             # your models
```

`OLLAMA_HOST=0.0.0.0` exposes the unauthenticated API to the whole network it
is on. Keep the host on a private LAN or a [Tailscale](https://tailscale.com)
tailnet, and firewall port 11434 from the public internet.

### On the client machine

```bash
# Private network (Tailscale or LAN): use the host's address
export ARWEN_OLLAMA_URL="http://<ollama-host>:11434"

# Verify before starting Arwen
curl "$ARWEN_OLLAMA_URL/"
arwen
```

Persist the export in your shell config (`~/.bashrc`, `~/.zshrc`, or
`set -Ux ARWEN_OLLAMA_URL ...` in fish).

**The same config works on both machines.** Arwen resolves the URL at load
time: if it names the machine Arwen is running on (its hostname, LAN address
or tailnet address), it is rewritten to `http://localhost:11434`. So on the
client the remote address stays remote, and on the Ollama host it becomes a
native local connection instead of looping through the network.

---

## Recommended Ollama server settings

On a GPU host, flash attention plus a quantized KV cache keeps long contexts
on the GPU. Without flash attention, long contexts can spill to CPU and slow
down sharply.

```bash
sudo systemctl edit ollama
```

```ini
[Service]
Environment="OLLAMA_FLASH_ATTENTION=1"
Environment="OLLAMA_KV_CACHE_TYPE=q8_0"
Environment="OLLAMA_KEEP_ALIVE=-1"
Environment="OLLAMA_MAX_LOADED_MODELS=1"
Environment="OLLAMA_NUM_PARALLEL=1"
```

Then `sudo systemctl restart ollama`. Keep any `OLLAMA_HOST` line you already
have. Exact settings depend on the GPU and model; measure on your own machine.

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `ARWEN_OLLAMA_URL` | `http://localhost:11434` | Ollama API endpoint. A URL pointing at the local machine resolves to `localhost`. |
| `ARWEN_MODEL` | — | Model override (`provider:id` or bare Ollama id); beats the saved model. |
| `ARWEN_NUM_CTX` | `20480` | Context window size. |
| `ARWEN_THINK` | `high` | Reasoning level: off / low / medium / high. |
| `ARWEN_9ROUTER_URL` | `http://localhost:20128` | 9router gateway URL. |
| `ARWEN_9ROUTER_KEY` | — | 9router API key (or store it with `/9router key`). |
| `ARWEN_CONFIG_DIR` | `~/.config/arwen` | Config, memory and user skills. |
| `ARWEN_VENV` / `ARWEN_HOME` | auto | Launcher overrides for unusual checkouts. |

---

## Troubleshooting

### "Ollama is not reachable"

- Local: `sudo systemctl start ollama`
- Remote: check the network (`tailscale status`), that Ollama listens on
  `0.0.0.0`, and that `ARWEN_OLLAMA_URL` is correct:
  `curl "$ARWEN_OLLAMA_URL/"`.

Arwen does not exit when Ollama is down: she starts without a model, says so,
and picks one up when you pull it and run `/model`.

### "Model '…' is not installed" / no model

```bash
ollama list                              # what is available
ollama pull <model>                      # install one
arwen
/model <name>                            # select it
```

### A 9router model fails mid-session

The turn is retried on your local model and you are told why. Fix the key
(`/9router key`) or pick another model (`/model`).

### Slow responses over Tailscale

- Tailscale adds ~10–50 ms of latency, negligible with streaming.
- If unusually slow, run `tailscale ping <ollama-host>`; a DERP relay is much
  slower than a direct connection. Opening the tailnet's UDP port and
  enabling direct connections usually fixes it.

### Output degenerates into gibberish

Only prompt-mode (abliterated) models can spiral. Arwen has a built-in
degeneration detector that stops early. If it happens often, switch to a
native-tools model (`/model <name>`).

### Voice does not speak

Voice is optional and lazy-loaded. Check `/voice` for the engine and voice
list; the studio tier needs a CUDA-capable GPU and its own scratch venv (see
[DEVELOPMENT](DEVELOPMENT.md)).
