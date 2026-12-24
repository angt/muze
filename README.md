<div align="center">
<img width="680" alt="MUZE" src="https://github.com/user-attachments/assets/8ba75ea2-a176-4a3d-b004-bc07a0350290" />
</div>

# muze

Run [Meta Muse Glimmer 1.5 30B INT4][muse-glimmer] locally on your CPU.
No GPU required.

## Quick start

You need [Zig 0.17.1](https://ziglang.org/download/#release-0.17.1) and
about 14.4 GB of free disk space for the model.

Run these commands in a terminal on the computer where you'll use muze.
The first build can take a few minutes as muze tunes itself for your CPU.

```sh
git clone https://github.com/angt/muze.git
cd muze
zig build
./zig-out/bin/muze "Write a haiku about snow."
```

The first run downloads the model from Hugging Face and saves it as
`muze.bin` in the current directory. After that, you can run muze offline
from the same directory.

Replace the text in quotes with your own prompt. For longer replies,
use `-n` to raise the default limit of 32 tokens. For example, `-n 32K`
allows up to 32,768 new tokens. The model can finish earlier.

```sh
./zig-out/bin/muze -n 128 "Why do snowflakes have six sides?"
```

Use `./zig-out/bin/muze download` to download the model ahead of time
or `./zig-out/bin/muze --help` to see all options.

## Memory

The whole model doesn't have to fit in RAM. On macOS and Linux, muze
automatically adjusts how much it keeps in RAM and reads the rest from
disk. Use `--ram MiB` to set a budget or `--ram 0` to stream all weights.

## Benchmark

```sh
./zig-out/bin/muze bench
./zig-out/bin/muze bench pp512 tg128 --runs 5
```

Mapped MiB counts the weights accessed through the mapping per pass.
Stream MiB counts explicit reads per run. macOS also reports page-ins
and sustained throughput when the measured runs fault in pages.

## Test

```sh
zig build test
```

[muse-glimmer]: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4
