# Security

Adamantium runs a model server on your machine and binds to `127.0.0.1` unless you start it with `--host`, so
the intended shape is one workstation behind something you trust. If you do expose it, you are the reverse proxy,
the TLS termination and the access control, and `--api-key` (or `--api-key-file`, which keeps the key out of
`ps`) is the only thing between a request and the engine.

## What this project treats as a security issue

- A request that reaches the engine without the configured API key while the server is on its default
  localhost binding.
- A crafted request, model pack, image or control vector that corrupts memory in the engine or the server, on
  any platform CI compiles for.
- Reading files outside the paths the configuration names: the pack directory, `--api-key-file`, the image
  sources, the conversation-cache directory.
- A way for a request to make the process act on another host.
- A model pack that escapes the directory it was told to load from. Packs are weights plus metadata; metadata
  must not become a filesystem primitive.

## What is out of scope on this project's current terms

- A weakness that needs the server to have been started with `--host` on a public address and no API key. That
  is the documented "behind something you trust" case, and it is a deployment decision rather than a defect.
- Prompt injection against the model. It is a property of the model, and the pack's licence is what governs use.
- A quant, pack or GGUF that this repository does not ship or name in [models](docs/models/index.md).
- Anything reachable only by editing `basalt_config.json` yourself. If you can write the configuration you can
  already choose the flags.

## Reporting

Use **Report a vulnerability** on this repository's Security tab — private vulnerability reporting keeps the
details out of a public issue while they are still live. Please do not open a normal issue for it.

If that button is not offered here, open a blank issue whose title is `security` and whose body is one line,
and the maintainer will move the details somewhere private rather than discussing them in the thread.

There is no PGP key, no CVE program and no bug bounty. What there is: a small project where the maintainer reads
reports himself, runs the reproduction on the two cards this fork is tested against, and answers.
