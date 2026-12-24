<div align="center">
<img width="680" alt="MUZE" src="https://github.com/user-attachments/assets/8ba75ea2-a176-4a3d-b004-bc07a0350290" />
</div>

# muze

Run [Meta Muse Glimmer 1.5 30B INT4][muse-glimmer] locally on CPU.

## Quick start

Needs about 14.4 GB of free disk space for the model. The installer
downloads [Zig 0.17.1][zig] if it is missing.

```sh
curl angt.github.io/muze/install.sh | sh
muze "Write a haiku about snow."
```

The installer builds muze into `~/.local/bin`. This takes a few minutes
as muze tunes itself for the CPU. If it reports that `~/.local/bin` is
missing from `PATH`, add it and open a new terminal.

The first run downloads the model from Hugging Face into `muze.bin` in
the current directory. Later runs work offline from that directory.

`-n` raises the token limit, 32 by default; `-n 32K` allows up to 32,768
new tokens. The model can stop earlier.

```sh
muze -n 128 "Why do snowflakes have six sides?"
```

`muze download` fetches the model ahead of time. `muze --help` lists all
options.

## Memory

The whole model doesn't have to fit in RAM. On macOS and Linux, muze
automatically adjusts how much it keeps in RAM and reads the rest from
disk. Use `--ram MiB` to set a budget or `--ram 0` to stream all weights.

## Benchmark

```sh
muze bench
muze bench pp512 tg128 --runs 5
```

Mapped MiB counts the weights accessed through the mapping per pass.
Stream MiB counts explicit reads per run. macOS also reports page-ins
and sustained throughput when the measured runs fault in pages.

## From source

muze needs [Zig 0.17.1][zig]. The first build can take a few minutes as
muze tunes itself for the CPU.

```sh
git clone https://github.com/angt/muze.git
cd muze
zig build
./zig-out/bin/muze "Write a haiku about snow."
```

## Test

```sh
zig build test
```

[muse-glimmer]: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4
[zig]: https://ziglang.org/download/#release-0.17.1
