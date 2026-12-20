# Citron for Muse Glimmer

Citron runs Meta's Muse Glimmer 1.5 30B in INT4 (15.69 GB) on one RX 7900 XTX, with Meta's DFlash2 drafter and the model's vision projector. On [Strata's frozen prompts](benchmark-muse-glimmer.md#stratas-frozen-prompts) it decoded **143.24 tokens/s** with DFlash2 on Python and **103.71** on English.

Throughput in tokens/s with the frozen 65,024-token prompts (59,253 Muse Glimmer tokens) in the default 256K window.

| Workload | Prefill | Decode | Prefill (DFlash2) | Decode (DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| English | 1,154.3 | 42.90 | 1,148.6 | 103.71 |
| Python | 1,145.3 | 42.92 | 1,147.5 | 143.24 |

[Build and use](benchmark-muse-glimmer.md#build-and-use) · [Benchmarks](benchmark-muse-glimmer.md#stratas-frozen-prompts) · [DFlash2](benchmark-muse-glimmer.md#muse-glimmer-15-dflash2-on-the-rx-7900-xtx) · [Prefill](benchmark-muse-glimmer.md#muse-glimmer-15-prefill-on-the-rx-7900-xtx) · [Server](benchmark-muse-glimmer.md#the-server)

This repository is the `MuseGlimmer15/RX7900XTX` engine of Citron. The `citron` command, its OpenAI-compatible server and the chat UI come from the [citron core repository](https://github.com/kazuho/citron).

## Build

Install Ruby and its development headers, Rake, CMake, GNU Make, C and C++ compilers with OpenMP, Vulkan headers and loader, `glslc` and SPIR-V Tools, and the Ruby `rack`, `rackup` and `webrick` gems. Clone the core repository next to this checkout, so that the engine finds it in `../citron` until the `citron` gem is installed, and run `rake chat_ui` there for the chat UI. To install the engine as a gem instead, run `rake gem` here and `gem install citron-museglimmer15-rx7900xtx-0.1.0.gem`, with the `citron` gem installed. Installing fetches the llama.cpp commit this release pins, with Git, and builds the engine with the tools above; `citron -e MuseGlimmer15/RX7900XTX` then needs no `-I`. From a checkout, build the engine:

```sh
git submodule update --init
rake
```

## Use

The launcher in the core checkout loads this engine with `-I lib -e MuseGlimmer15/RX7900XTX`.

```sh
../citron/bin/citron -I lib -e MuseGlimmer15/RX7900XTX --listen -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --mmproj mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

- `--listen` serves the OpenAI-compatible endpoint and the chat UI at `http://127.0.0.1:8080/`; `--listen 9000` or `--listen HOST:PORT` choose another address. Without `--listen`, the prompt on stdin is sent as one user message; the answer goes to stdout and the reasoning to stderr.
- Add `--draft` with the DFlash2 drafter for speculative decoding.
- The server renders chats with the model's own template, returns its reasoning and tool calls, and keeps sessions in the prompt cache.
- For image input, add `--mmproj` with the model's projector.
- The default context is 262,144 tokens. With the drafter and the projector the server uses 22.8 GiB of VRAM.
- `../citron/bin/citron -I lib -e MuseGlimmer15/RX7900XTX --help` lists the engine's options.
- `bin/citron-engine` runs one generation with timings, for benchmarks and profiling; `bin/citron-bench` uses it.
