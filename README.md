# muze

Run [Meta Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4).

## Build

Needs Zig 0.17.1. Build on the machine that will run inference.

```sh
zig build
```

## Run

The first run downloads the weights into `muze.bin` in the working
directory (about 14.4 GB).

```sh
./zig-out/bin/muze -n 8 'The capital of France is'
./zig-out/bin/muze --verbose -n 8 'The capital of France is'
```

`muze --help` lists all options.

## Benchmark

```sh
./zig-out/bin/muze bench
./zig-out/bin/muze bench pp512 tg128 --runs 5
```

## Test

```sh
zig build test
```
