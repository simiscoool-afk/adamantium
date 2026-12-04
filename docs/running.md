# Running the server

Settings: [configuration](configuration/index.md). Diagnostic flags: `bin/basalt --help`. Several models: [models and the router](configuration/models.md). What each answer means to a client: [the HTTP interface](api.md).

## Start-up

The page is up at once and the model loads behind it. The header reads `Loading` with the percent over a progress bar while weights load; choosing a model in the picker loads it. `/health` and `/metrics`
show the load. A failed start-up load ends the server. Requests wait during a load and get a 503 if it fails. The engine finds its install root from the executable's own location, so `data/` must sit beside `bin/` (or pass `--expert-profile`).

## Concurrent requests: `--parallel N`

`--parallel N` (1 to 8) serves N requests at once in batch slots. Further requests wait in arrival order. `--max-context` is shared:
each slot holds `max-context / N` tokens (`--parallel 4 --max-context 262144` gives four slots of 65,536). A request longer than its slot
is refused with a 400 that names the length. `--slot-full-context` gives every slot the whole `--max-context`, at N times the KV cache.

Each slot keeps two checkpoints (end of the system prompt, last turn), so requests that share a long system prompt read it once.

### Session affinity

With `--parallel`, a request that names its session goes to the slot that session last used, so the next turn continues the K/V already
there. The session is the first of these headers that is set, then the request body's `session_id`: `x-llm-flow-id`,
`x-claude-code-session-id`, `x-session-id`, `x-session-affinity`. A request with none picks a slot by the longest shared prefix, then
the least recently used. When the session's slot is busy, the request takes that normal pick and the session's slot becomes the new
one. Claude Code sends one `x-claude-code-session-id` for a session and its parallel subagents, so their overlapping requests spread
over slots.

### Prompts beside decoding slots

A prompt of up to 16,384 tokens is read at once, and the slots wait a few seconds. A longer one is read beside them, on its own thread,
while the slots keep decoding. A short request that arrives meanwhile goes first at the end of the current chunk.

## The console log

Every line starts with `[server]`. Values are `key=value`. Start-up prints a legend, a line per model, `ready`, `loaded`, `kv`, `slots`.
While a prompt is read, a slot prints `pp=<read>/<total>` with the rate. While requests generate, a `live` line appears every 2 s.
Each request ends with one `done` line:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<prompt tokens>/<cached>c`: the rate counts newly read tokens only.
- `acc`: drafts accepted over drafts offered. `dl`: tokens per window. Both are absent when the request did not draft.
- `end`: `stop`, `length`, `cancelled`, `disconnect` or `error`.
- `hit`: expert cache hit rate. `pcie`: share of routed experts read over PCIe.

The engine's own `basalt ...` lines go to `~/.cache/basalt/<id>/engine.log`, one folder per model file (`<id>` is 16 hex digits
taken from the file); `[server] engine log: PATH` names it when the engine fails to start. The folder also holds the conversation
cache. Nothing is unpacked from the model file: the server reads the tokenizer from its sections, and the engine and `basalt-vision`
read the vision projector inside it.

## The stats page

The server's address serves a page. It reads `/api/state/stream` and `/api/logs/stream` rather than polling: one pushed
snapshot shared by every open tab, and a log tail that carries its own cursor. Six tabs cost one metrics build a second,
and the panels cannot disagree with each other the way four independent polls can.

Along the top: decode and prefill rates with 60 s charts, and the expert map — where the experts are, by tier. Below it,
four tabs. **Requests**: the queue, the recent requests with their endpoint and rate, tokens per request, the best run
since the server started, the conversation cache, session totals. **Slots**: each engine slot's own request, context
fill, cache reuse and draft acceptance. **Hardware**: per card — load, power, temperature, VRAM, PCIe link and traffic —
then CPU, RAM and disk. **Logs**: the console lines as they arrive. The footer ticks the newest line and the totals.

Start the server with `--api-monitor` and `/api-monitor` adds a request browser: the last 100 calls per model with
their prompt, answer, reasoning and tool calls, side by side. It is a flag rather than a feature you get, because
what it keeps is what people asked your model and what it said back — held in RAM, served to whoever has the API key,
and gone when the server restarts.

Three figures worth knowing where to find, all from the same snapshot:

- **Conversation cache**, in the Requests tab: chats parked in RAM and their bytes, evictions, and the last restore's
  tokens and milliseconds (`conversation`: `parked`, `bytes`, `evictions`, `restored`, `restored_ms`). The block appears
  once there is something to say. A `Parking refused` row shows only when the engine reports refusals — a build that
  never reports one shows no row rather than a zero a reader would take for "none happened". The server reads these from
  the engine's `conversation cache:` lines and clears them when the engine unloads, sleeps or restarts; a model that
  parks without printing a line (DeepSeek) shows them after its first restore, without evictions.
- **Totals**, in the same tab and again in the footer: requests served, prompt tokens read, tokens reused from cache and
  written, and the time spent reading and generating since the server started (`totals`).
- The **header word** — `Thinking`, `Answering` or `Tool call` — is `live.phase`, and it appears only while exactly one
  request runs. With more than one, the slot count is the honest statement: the page says `2 slots · 2 busy` rather than
  picking one request's phase and implying it covers both.

The log panel shows the engine's long cache lines short (`cache: restored 187k tokens in 912 ms`); the log and `/api/logs`
keep the raw line.

## Conversations on disk: `--conversation-cache-disk-mib`

Off at 0. With a budget, conversations of at least 8,192 tokens are written to `conversations` in the model's cache folder when they leave
RAM, a session, or at exit. Only the system prompt's and the last three turns' states are stored. Files are bound to the model and settings
they were made with, and checked by hash; a bad file is deleted. The folder is capped by the budget (least recently used first), and a
write always leaves 4 GiB of the volume free. After a restart, a prompt that starts with a stored conversation reads it back.

## Sleep: `--idle-sleep`

After the given seconds without requests, the engine frees its VRAM (the driver moves the GPU state to host memory). The process and its
RAM copy of the experts stay. The next request wakes it in seconds. Linux only. The server stays awake when the GPU state would not fit in
free RAM with 8 GiB to spare. `--idle-unload` ends the process instead.

## Parking: `--model-cache-mib`

With several models configured, switching means ending the model you leave and loading the next one from its weights.
With a budget, the model the router switches away from **sleeps** instead, by the same driver call `--idle-sleep` uses:
its process, its RAM copy of the experts and its conversations stay, and its VRAM goes to whichever model has the turn.
Its next request wakes it in seconds instead of loading it again. `0`, the default, keeps the old behaviour.

The number is the RAM all parked models together may hold. The least recently used one is ended when parking another
would pass the budget, and a model whose own state is bigger than the whole budget is ended at once and says so in the
log. Parked RAM is not reserved RAM: another process can still take it, so a background check ends parked models,
oldest first, once available RAM drops under 8 GiB — the same margin a sleep insists on. Starting this needs two or
more models, the real engine (not `--mock-engine`), and Linux; anything else is refused at startup rather than
discovered at the first switch.

`POST /models/unload` for a parked model ends it where it sleeps: waking it first would ask for the VRAM the current
model holds.

## Loading and unloading on request

`POST /models/load` and `POST /models/unload` — the same endpoints as `/v1/load` and `/v1/unload` — load a model or free
it without restarting the server. The body is `{"model": "<name>"}` for one of several models, or `{}` for the model the
page shows. The answer is `{"status": ...}` with that model's `/v1/status` fields; a name this server does not have is
`404`, and unloading while a request is running or queued is refused with `409 model_busy`. Both require a JSON body and
no foreign `Origin`, so another site's page cannot control the model; with `--api-key` the key is what admits a caller.
`--idle-sleep` and `--idle-unload` do the same on a timer.

## Memory floors

Basalt refuses settings that would leave the machine without memory, and never shrinks what you asked for:

- `--vram-reserve-mib` below 256 is refused on Windows and WSL2 (128 on Linux): less free VRAM makes the driver page GPU memory.
- `--ram-reserve-mib` (default 2048) is the RAM left free for the rest of the system. The engine allocates its host buffers
  first, or holds their RAM when it page-locks them later; the expert tiers then take the free RAM less the reserve and less
  the driver's tracking of the pages they pin (`RAM floor ...` in the start log). When some experts stay in the file, the
  tiers also leave the OS file cache they are read through a floor: one prompt chunk's file reads and two layers' share of
  those experts, at least 4 GiB. Programs left idle beside a small reserve may be swapped out.
- While serving, the RAM guard holds the reserve: below it, it parks conversations to disk or drops them. A request waits up to 30 s
  for RAM to return. A running request stops with an error only when RAM is critical (under 1 GiB free, or below the reserve under
  memory pressure). `--ram-reserve-mib 0` turns the guard off.
- Experts on the SSD give one warning, the same for every model: `N experts on SSD (X GiB) · free X GiB RAM`. The console
  repeats it and the stats page turns its Experts block amber.
- The disk tier keeps its floor a GiB above the reserve.
- `--resident-budget-gib` that would leave less than the floor is refused with the largest safe value.

## Vision: `--vision`

`--vision off | dynamic | cpu | <GPU number>` (config: `"vision"` in `server`). The encoder is Basalt's own, and all modes give bitwise
identical embeddings. All of them read the projector in place from the model file's `vision/mmproj` section. The text can still
differ between modes: the sidecar's VRAM cost shrinks the expert cache, and which experts run on the GPU or the CPU shifts the
last bits of the logits, so a greedy answer can fork after some tokens (`dynamic` does the same with a different cache size).

| Mode | Encoder runs | VRAM cost |
| --- | --- | --- |
| `off` | none | none |
| GPU number | sidecar `bin/basalt-vision` on that card | about 2.2 GiB of its expert cache |
| `dynamic` | inside the engine, on the main GPU | none at rest (0.85 GiB pinned RAM) |
| `cpu` | sidecar on the CPU | none |

`dynamic` borrows the cache's last slots per image and refills them afterwards (about 70 ms), so the cache is identical after. Which
images a request may name: [image sources](configuration/image-sources.md). An image may not sit in a system prompt.

## Video

With image input on, Qwen3.8-Flash-Next also reads video. A user message names a video as it names an image, from
the same [sources](configuration/image-sources.md):

| API | Part |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`; llama.cpp's `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`, or a `url` source |

Frames are sampled as the model's own processor samples them: 2 a second, 4 to 768, evenly spaced. A part may set `fps` (up to 60)
and `max_frames` (4 to 768). All frames are scaled to one size so the whole video fits `video-max-tokens` (default 8192 image
tokens), and each pair of frames is read as one picture with its time in the prompt. Audio and rotation metadata are not read: a
phone's portrait clip arrives sideways.

Decoding uses FFmpeg 6, 7 or 8 from the machine ([platforms](platforms.md#ffmpeg-for-video)). At start the server prints
`video  on, FFmpeg 8 (...)`, or `video  off` with the reason, and then a video is refused with that reason. A video may be 1 GiB.

Frames decode on the encoder's GPU with NVDEC (H.264, HEVC, AV1, VP9 and the older codecs FFmpeg's NVDEC takes); a stream NVDEC
refuses decodes on the CPU, with the same pixels. With `dynamic` the expert cache lends NVDEC the memory for the decode when no
reply is running (tens of ms to lend and refill); beside a running reply the video decodes on the CPU, and the reply keeps going
until the frames are encoded. Another question about the same video, in the same chat or a new one, starts from the video
already read.

NVFP4 pack, `dynamic`, 400 W + 180 W, cold, time to the first token (measured upstream on Blackwell; this fork builds no NVFP4
pack, and Ada timings are still open): a 30 s 1280x720 clip (8,202 prompt tokens) 2.7 s; a minute of 3840x2160 HEVC 5.2 s
(decode 2.6 s, encode 0.3 s, prompt read 1.9 s); of 1920x1080 H.264 4.3 s. A new question on the same 30 s clip: 0.4 s.

## Tokenizing without generating

`POST /tokenize` answers with the model's token ids for `{"content": "..."}`, and `POST /detokenize` with the text of
`{"tokens": [1, 2, 3]}` — the tokenizer over HTTP, with no request to the engine. Special-token text (`<|im_start|>`) is
read as its one token unless you send `"parse_special": false`, which takes the same text as its bytes. Both answer for
the model the page shows, or for a named one with `"model"`. A token id outside the vocabulary, or a body that is not
what it says (`content` not a string, `tokens` not a list of ids), is a `400` that names the field. When you want the
count of a whole chat prompt rather than of a string, that is `POST /v1/messages/count_tokens`, which renders the
template first.
