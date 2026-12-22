<p align="center">
  <img src="logo.png" alt="Egg Run" width="128" />
</p>

<h1 align="center">Egg LLM</h1>

<p align="center">
  A language model running <b>inside an egg</b>, computed on the <b>Mac's own GPU</b>,
  and driven from inside the egg.
</p>

## Where this runs

An **egg** is a complete computer as a file: a full operating system with its own kernel in
a hardware-isolated virtual machine, run by [Egg Run](https://eggrun.ai) on Apple silicon.
Egg LLM runs in a Linux egg and chats with a model whose computation happens on the Mac's
GPU.

- **Guest:** aarch64 Ubuntu or Debian, with `GPU virgl` in its Eggfile.
- **Host:** an Apple silicon Mac running Egg Run.
- **Path:** llama.cpp's `ggml-virtgpu` backend in the egg sends each compute graph over the
  egg's GPU device; the Metal backend inside Egg Run computes it.

The ready-made egg with all of this in it, and a chat window, is
[LLaMA Linux](https://github.com/LLaMALinux/ai): `egg run egg/ai`.

## What is here

| Program | What it does |
|---|---|
| `egg-llm` | a streaming chat in the terminal; the conversation stays in the model's cache, so each turn computes only what is new |
| `llm-infer` | one prompt in, one answer out, for scripts; `--self-test` checks that the GPU path really computes |

Both are plain Rust with no dependencies. They link the `libllama` that `build.sh` builds
from llama.cpp at the commit in `llama-version.env`, which is the commit Egg Run's own
half of the path is built from.

## Run it (in the egg)

```bash
./build.sh    # install dependencies, build llama.cpp and the two programs
./test.sh     # download a small model and run the self-test
./egg-llm     # chat with the model
```

Keep the model in your home folder: `/tmp` is emptied at every start.

Running `./test.sh` and then `./egg-llm` in the same session needs Egg Run 0.7.7 or later.
Before that an egg could start one such program per run, and the second one stopped with
"the API Remoting backend library failed to initialize its backend library".

## Model choice

Prefer **standard-attention** models (Qwen, Llama, Mistral, Gemma) over
**linear-attention** ones (Mamba/SSM, Gated Delta Net, GLA, RWKV) at the same size. Each
compute graph is one round trip between the egg and the Mac; linear-attention models need
many more of them for each token, so their speed falls well below a standard-attention
model of equal size.

## Measured

Qwen2.5-0.5B-Instruct (Q4_K_M), every layer on the GPU: 295 to 350 tokens a second on an
Apple M5 Max, recorded 2026-06-19, with the egg's desktop drawing alongside it.

---

**Egg Run** · [eggrun.ai](https://eggrun.ai) · Camouflage Networks, Inc. · Apache-2.0
