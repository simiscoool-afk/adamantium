# Community runs

[简体中文](zh/community.md)

Benchmark runs submitted by users, all taken with the same preset so the rows compare, live in `docs/community/benchmarks.json`. Most of them are Basalt's Blackwell runs, inherited with the fork. The two Ampere rows — a 12 GiB RTX 3080 Ti beside a 16 GiB RTX A4000 in one Windows box, submitted by @Codemaster64 — were taken on Adamant `518b3173`, the commit this fork descends from: the serving work this tree has added since is not in their numbers, and no row here has been taken on this fork's own build yet. Every row records the engine `commit` it was measured on, so a row can always be read against the tree it came from.

## Add your run

1. Stop any running Basalt server (the GPUs must be free), then run `basalt-bench --community --model PACK`. It starts its own engine (three times, once per measurement), shows the load progress on stderr while each one starts, adds its row to `docs/community/benchmarks.json` and prints it. It uses every visible Ada GPU: a second card becomes the peer, and `CUDA_VISIBLE_DEVICES=0` gives a single-card row.
2. `--submitter NAME` is required: the name you want shown (one name with no spaces, up to 40 characters; it is not verified). `notes` (up to 200 characters) is optional and added by hand.
3. Review the row in `docs/community/benchmarks.json`, commit it and open a pull request. If the bench could not write the file, it prints the row and says where to paste it.

The row records `model` (`Qwen3.8-Flash-Next`, the name the model's adapter reports for the pack's architecture, not its file name) and `kv`, the KV cache format the run used: the preset passes `--kv int8`.

You need enough free RAM that no expert is read from the SSD; the bench checks this and refuses to print a row otherwise.

Optional fields, recorded by `--community` before the engine starts (`basalt-bench --hardware` prints them alone):

- `cpu`: the processor and its physical core count, e.g. "AMD Ryzen 9 9950X, 16 cores".
- `ram_gbps`: host RAM read speed in GB/s, one thread per physical core streaming a 2 GiB buffer, best of several passes.
- per GPU, `pcie`: the link as the driver reports it, e.g. "5.0 x16": the maximum generation (the current one drops at idle) and the current width (the maximum width is the card's, not the slot's, so a slot shared between two cards reads x8).
- per GPU, `h2d_gbps`: pinned host-to-device copy speed in GB/s, best of several 256 MiB copies.

The bench writes the file in the house format. After a hand edit, run `python3 tools/check_benchmarks.py --fix docs/community/benchmarks.json`; it rewrites the file in the house format and validates it. CI runs the same checker without `--fix` and fails on any other format. A benchmark-only pull request skips the full build.
