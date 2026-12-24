<div align="center">
<img width="680" alt="MUZE" src="https://github.com/user-attachments/assets/8ba75ea2-a176-4a3d-b004-bc07a0350290" />
</div>

# muze

Run [Meta Muse Glimmer 1.5 30B INT4][muse-glimmer] locally on CPU.

## Quick start

Needs about 14.4 GB of free disk space for the model.

```sh
curl angt.github.io/muze/install.sh | sh
muze "Write a haiku about snow."
```

The installer builds muze into `~/.local/bin`. This takes a few minutes
as muze tunes itself for the CPU. If it reports that `~/.local/bin` is
missing from `PATH`, add it and open a new terminal.

The first run downloads the model into `muze.bin` in the current
directory. Later runs work offline from that directory.

## Longer answers

Replies stop after 32 new tokens by default. `-n` raises the limit,
and `-n 32K` allows up to 32,768 new tokens. The model can stop earlier.

```sh
muze -n 128 "Why do snowflakes have six sides?"
```

More options: `muze --help`.

## Memory

The whole model doesn't have to fit in RAM. On macOS and Linux, muze
adjusts how much it keeps in RAM and reads the rest from disk. Use
`--ram MiB` to set a budget, or `--ram 0` to stream all weights.

## From source

muze needs [Zig 0.17.1][zig]. The first build can take a few minutes as
muze tunes itself for the CPU.

```sh
git clone https://github.com/angt/muze.git
cd muze
zig build
./zig-out/bin/muze "Write a haiku about snow."
```

Use `muze bench` for offline benchmarks, `muze check` to verify generation
with a local model and `zig build test` to run the test suite.

[muse-glimmer]: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4
[zig]: https://ziglang.org/download/#release-0.17.1
