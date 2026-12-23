<div align="center">
<img width="680" alt="MUZE" src="https://github.com/user-attachments/assets/8ba75ea2-a176-4a3d-b004-bc07a0350290" />
</div>

# muze

Run [Meta Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4).

## Build

Needs Zig 0.17.1. Build on the machine that will run inference.

```sh
zig build
```

## Run

The first run downloads the weights into `muze.bin` in the working
directory (about 14.4 GB). To prepare the model ahead of time, run
`muze download`. It reuses an existing compatible pack offline.

```sh
./zig-out/bin/muze hey
```

`muze --help` lists all options.

On macOS and Linux, Muze checks whether mapped weights stay in RAM and
streams more of them if pages are evicted. Use `--ram MiB` to fix the
budget or `--ram 0` to stream all weights.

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
