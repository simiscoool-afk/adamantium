# The HTTP interface

One engine answers three dialects. This page is what a client can rely on: which paths exist, what each refusal
means, which ones are worth sending again, and what an error body looks like on the API you called. Server options
are in [configuration](configuration/index.md); how the server behaves while it loads or swaps is in
[running the server](running.md).

## The dialects

| Path | Body | Notes |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions | tools, streaming, structured output |
| `POST /v1/messages` | Anthropic Messages | sends `anthropic-version`; `POST /v1/messages/count_tokens` answers a count, not a reply |
| `POST /v1/responses` | OpenAI Responses | stateless: there is no stored response to continue, and a 404 says so instead of failing quietly |

All three reach the same slot, the same sampler and the same chat template, so a reply is the same reply whichever
door it came in by. `model` names a served model, or is left out to use the one the server shows.

## Keys

Set one with `--api-key` or `--api-key-file`; send it as `Authorization: Bearer …` or as `x-api-key` (the
Anthropic SDKs' header). With no key configured every path is open, which is the default for a machine that only
serves itself.

`GET /health` never needs a key: a probe has to be able to ask whether the server is up, and whether it wants a
key at all — its answer carries `"api_key": true|false`. Everything that reveals or changes state (`/props`,
`/metrics`, `/status`, `/slots`, `/api/logs`, `/v1/models`, the token and control endpoints) asks for one when the
server has one. The web page at `/` is served to anyone who can reach the port; the controls in it work only when
the request comes from the server's own address, so a page loaded across the network can look but not load.

## Statuses, and whether to send again

| Status | What it means | `Retry-After` | Send it again? |
|---|---|---|---|
| 400 | the request itself: no body at all, a body that is not JSON of the expected shape, a field of the wrong type, a field the server cannot honour (`n` above 1: the engine generates one sequence) | none | no — the same body fails again |
| 401 | missing or wrong key | none | no — the key is the problem |
| 403 | a `Host` or `Origin` the server will not answer, or a control sent from somewhere other than the server's own page | none | no |
| 404 | no such path, or a model this server does not serve | none | no |
| 405 | the path is a route, but not one this method answers — `Allow` names the verb it does take | none | no — send it with the method `Allow` gives |
| 409 | a model load or unload refused because requests are active or queued | 2 s | yes, once requests drain |
| 413 | a body over `--max-payload-mib`, or over 64 KiB for a control request | none | no |
| 415 | a control request, or (with no `--api-key`) a request from a web page, without `Content-Type: application/json` | none | no — send JSON |
| 503 | the server could not answer this one | see below | usually yes |
| 500 | the engine failed on a request it accepted | none | the next request restarts it |
| 501 | a method outside the registry (`PROPFIND`, `MKCOL`): this server implements no path under it | none | no |

A 405 means the address is right and the verb is not — `GET /v1/chat/completions`, or `POST /metrics`. The answer names
the path, names the method that works, and repeats it in `Allow`, so a client can correct the call instead of guessing
whether the URL was wrong at all. The same answer covers a method this server does not implement anywhere —
`PUT /v1/chat/completions`, `DELETE /metrics` — because there the address is still right and the verb is still the
mistake. What is not a route stays a 404 under every method: a 405 would claim it is one.

`Retry-After` arrives only on the refusals that will read the same way if asked again, and its value is how long
the server expects to be in that state:

- a model still loading — 5 s. The first request after a start pays for the load; a later one waits.
- a card held by another program, below `--min-free-vram-mib` — 10 s, the memory has to be let go first.
- a control refused for active requests — 2 s.
- an engine that died too often on the way up — the guard names the exact seconds it will keep refusing for.

A 400 carries no hint, because waiting changes nothing. Neither does an engine that ended mid-request: the
server's own next request starts it again, so a delay the client added on its own would only make it later.

415 is about who is asking, not about whether the bytes are JSON. A script or an SDK sends no `Origin` header, and on a
model route it is never asked to declare a content type: a `POST /v1/chat/completions` carrying
`Content-Type: text/plain` with a JSON body in it is a normal 200, and a body that is not JSON at all is a 400 about the
JSON. Two places do enforce it. **Control requests** — `/load`, `/unload`, `/api/pricing`, `/api/totals-reset`,
`/api/monitor/clear` — must name `application/json`, always, key or no key, from any client, because only the server's
own page may send them. And on a server running **without** `--api-key`, any `/v1/` request that carries an `Origin` must
name it too: a browser adds `Origin` to a cross-site form submission, and with no key to check, insisting on the JSON
type is what stops another site's page from pushing a request at the model. With `--api-key` set the key *is* that check,
and the type is not asked for; a page on an origin the server was never told about is a 403 before either is looked at.

## Error bodies

Each dialect gets its own envelope, on a plain answer and on a stream alike:

```jsonc
// /v1/chat/completions                          // /v1/messages
{ "error": { "type": "invalid_request_error",    { "type": "error",
             "message": "…",                              "error": { "type": "invalid_request_error",
             "param": null, "code": null }                          "message": "…" } }

// /v1/responses
{ "error": { "message": "…", "type": "invalid_request_error", "param": null, "code": null } }
```

`error.type` is always present; where an answer does not name one, it takes the type its status means
(`not_found_error` for a 404, `authentication_error` for a 401, and so on). Two names are this server's own and are
kept as they are: `model_busy` on a refused control, and `server_error` on an engine that could not be reached.

A stream that fails after its headers went out — a request that waited for a model swap, say — gets the failure as
an error event in the same shape, so one parser covers both:

```text
data: {"error": {…}}          then  data: [DONE]        # /v1/chat/completions
event: error
data: {"type": "error", "error": {…}}                    # /v1/messages, /v1/responses
```

## Where a stream's token counts ride

By default `usage` arrives on the chunk that carries `finish_reason`. Ask for OpenAI's shape —
`"stream_options": {"include_usage": true}` — and the counts move to **one extra final chunk** with `"choices": []`,
and the finish chunk's `usage` becomes `null`:

```text
data: {"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": null}
data: {"choices": [], "usage": {"prompt_tokens": 246, "completion_tokens": 29, "total_tokens": 275, …}}
data: [DONE]
```

A stream that does not ask still carries its counts on the finish chunk, where OpenAI sends none at all: the stats page
and the request monitor read them from there, so removing them for a plain request would cost the server its own
instrumentation. A `stream_options` that is not an object, or an `include_usage` that is not a boolean, is a `400`
before the stream opens — a client that asked for a usage chunk and received none has otherwise no way to find out why.
Other keys inside `stream_options` are ignored.

## An answer always arrives

A refusal is delivered as that answer, never as a dropped connection. This is not obvious: a 401 that is written
before the request body has been read leaves a client still writing, the reset that follows arrives instead of the
answer, and every SDK reports "could not reach the server" rather than "your key is wrong". So the server drains
the announced body before it refuses — in pieces, keeping no copy, waiting no longer than 5 s for a client that
stopped sending. A body already over the limit is not drained, because that answer closes the connection by design.

Every response carries `Connection: close`. The server is a single process reading and writing request bodies of
hundreds of megabytes; keeping a socket open between them buys a stalled keep-alive reader for a card that is
already busy.

## A message's `content`

`content` is a string, including the empty string. It is `null` in exactly one case, the one OpenAI's own API
defines it for: an assistant message that is only a tool call. Reasoning a model emits arrives separately as
`reasoning_content` on the chat dialect and as a `thinking` block on Anthropic's, so an answer's text stays what
the model would have said out loud.

## Tokens and models, without generating

- `POST /tokenize` and `POST /detokenize` drive the tokenizer over HTTP without taking a slot —
  [tokenizing without generating](running.md#tokenizing-without-generating).
- `POST /models/load` and `POST /models/unload` change what is resident —
  [loading and unloading on request](running.md#loading-and-unloading-on-request).

Both groups take the same guard as a load: a key when the server has one, and the server's own page when it does
not.

## Server state

| Path | Answer |
|---|---|
| `GET /health`, also `GET /api/health` | up, loaded, loading, percent, context, whether a key is wanted, swap state. No key, either path. |
| `GET /props` | what the server is: version, model and alias, geometry, the flags it was started with |
| `GET /metrics` | counters: requests in flight and queued, tokens per second, the conversation cache's figures, and — always — the lifetime totals with `cost_usd` and the rates it was computed from. `?model=` for one model; `?format=prometheus` (or an `Accept: application/openmetrics-text`) answers Prometheus 0.0.4 text instead of JSON |
| `GET /status` | the current or last request, its rate, and the tail of its answer |
| `GET /slots` | one row per decoding slot: what it holds, what it is doing; and `accept_pos` and `accept_hist` for the drafts by position and `hit` for the expert tier split, from the console the server asks for as soon as the engine is ready — keys absent, not zero, until the engine answers `STATS` |
| `GET /api/logs` | the server's own recent log lines |
| `GET /api/logs/stream` | the same lines as a Server-Sent Events stream: the backlog, then each new one |
| `GET /api/state/stream` | the whole `/metrics` snapshot plus `slots`, pushed; what the stats page reads |
| `POST /api/pricing` | set the per-million rates; a number or `null` each. The server's own page, `application/json` |
| `POST /api/totals-reset` | close the costing window: counters to zero, the old file kept as `.prev.json`. Needs `totals-file` |
| `GET /api-monitor` | the request browser — **only with `--api-monitor`**; the page itself needs no key |
| `GET /api/monitor` | the last 100 requests per model: prompt, answer, reasoning, tool calls. Needs a key |
| `POST /api/monitor/clear` | forget the finished ones; the server's own page only |
| `GET /v1/models` | OpenAI's list shape; `/models` answers it too |
| `GET /v1/models/<id>` | one model: the row the list carries for it, resolved by either name a request may use. Unknown → `404 model_not_found` naming the id; `/models/<id>` answers it too |

The same figures are on the browser page at `/` — [the stats page](running.md#the-stats-page).

## The card's own numbers

`hardware.gpus[]` reports what NVML says per card: `util`, `mem_used` / `mem_total`, `temp`, `power` / `power_limit`, the
PCIe link (`pcie_gen`, `pcie_gen_max`, `pcie_width`) and its traffic (`pcie_rx_mb`, `pcie_tx_mb`), and three that answer
*why* a card is slow rather than only how slow it is:

- `sm_clock`, `mem_clock` — MHz at the moment of the sample.
- `throttle` — the reasons NVML says are holding the clocks down, as words: `power cap`, `hardware slowdown`,
  `sync boost`, `thermal`, `hardware thermal`, `power brake`. An empty string means nothing is holding it; `null` means
  the driver would not say. Those are different answers and the field distinguishes them. A card idling at low clocks,
  or one with application clocks pinned, is *not* being slowed while it works and is not reported as if it were.
- `hardware_static.gpus[].bus` — the PCI address (`0000:11:00.0`), because two identical cards in one box are told
  apart by nothing else, and a log line about "GPU 0" is worth little when the cooling problem is in slot 11.

`hardware.disk_hist` is the last 60 seconds of the disk read rate, beside the live `disk_read_mb`. One number cannot
tell a burst from a leak, and only the burst is what makes an expert arrive late and decode stall — the first place it
shows is a GPU that looks idle while a request crawls.

Every one of these is `null` where it cannot be read, never a guess: an older driver without the clock call, a card
NVML will not open, a machine with no disk counters. A dashboard should be able to tell "zero" from "unknown", and so
should you.

The same numbers reach a scraper. `GET /metrics` asked with `Accept: text/plain` exposes them per card, on
`gpu` and `name` labels: `basalt_gpu_sm_clock_mhz`, `basalt_gpu_mem_clock_mhz`, `basalt_gpu_power_limit_watts`,
`basalt_gpu_pcie_link_generation`, `basalt_gpu_pcie_link_generation_max`, `basalt_gpu_pcie_link_width`, and
`basalt_gpu_pci_bus_id` (always `1`, carrying the bus id as a `bus` label, because a bus id is not a number).

Throttling is two metrics because they answer two different questions. `basalt_gpu_throttled` is `0` or `1` and is
the thing to alert on. `basalt_gpu_clock_throttle_reason` names the condition on a `reason` label, one series per
active reason — a card held by both power and heat reports both. The `reason` values come from the fixed table in
`serve/util/telemetry.py`, never from driver text, so a phrase containing a quote cannot corrupt an unauthenticated
scrape. Two rules worth stating because a dashboard cannot infer them:

- an unheld card reports `basalt_gpu_throttled 0` **and** `reason="none"`. Silence and a zero are different answers,
  and only one of them can be graphed;
- when NVML cannot answer, **neither is emitted**. A card whose throttle state is unknown must not appear healthy.

`basalt_gpu_power_watts` next to `basalt_gpu_power_limit_watts` is the pair that explains a capped machine: draw at
the limit with `reason="power cap"` is a deliberate choice, and the only way to see it without a shell on the box.

## The two streams

Both are Server-Sent Events, both need the API key like every other data route, and both are bounded: eight live
readers each, and a ninth is answered `503` rather than queued, because a stream that starts ten minutes late would
show a page that is quietly stale.

`/api/state/stream` publishes **one** snapshot shared by all readers — a worker builds it when something it would show
actually changes, and at least once a second — so six browser tabs cost one metrics build, not six. `/api/logs/stream`
sends the backlog first and then only what is new, carrying a cursor: `next` and `instance_id`. Reconnect with those
and you get exactly the lines you missed. If the server restarted, `reset` is true and the cursor is from another
process, so the reader starts over rather than showing a gap as though it were complete. If the ring rolled past the
cursor, `dropped` says so once; the missed lines are gone and the page says that instead of pretending.

A proxy in front of either must not buffer: both send `X-Accel-Buffering: no` for exactly that reason.

## Ending a reply's thinking: `POST /v1/answer_now`

A reasoning model can spend its whole budget thinking while the person waiting has already decided they want the answer.
`answer_now` ends the thinking of a request that is still running: the reply goes on from where it stands and answers
with what it has, rather than being cancelled. `/props` lists `answer_now` among `basalt.capabilities`, so a client can
ask whether the server it is pointed at has it.

Name the request one of two ways:

- **`{"request_id": "..."}`** — the reply to end. That is the `id` in every completion body and the same value the
  response carries in its **`X-Request-Id`** header, which is how a streaming client learns it: its own `id` only
  arrives in the first chunk. An id the client sent as `x-client-request-id` works too, and is answered the same way.
- **the session** — the conversation's id, from the `X-Session-Id`, `x-llm-flow-id`, `x-claude-code-session-id` or
  `x-session-affinity` header that its other requests carried, or as the body's **`session_id`**. A session addresses
  the newest live request of that conversation. There is no `session` key in the body; sending one reads as "nothing was
  named".

A success is `200` with `{"object": "answer_now", "request_id": ..., "state": ...}`, and `state` is what the request
was doing when the ask landed — `queued`, `prompt` or `thinking`. Every other answer is a refusal, and its code says
which kind:

| | |
|---|---|
| `400 no_target` | neither a `request_id` nor a session was named |
| `404 unknown_request` | no running or recent request carries that id |
| `404 unknown_session` | that session has no request running now |
| `409 not_thinking` | the request exists but cannot be answered early; the body says the `state` it is really in, `finished` for a reply that is already over |

A `request_id` that is not a string is a `400`. The ask itself is a flag the running reply reads as it goes, so asking
costs nothing and a reply that has already stopped thinking is left alone rather than disturbed. Asking again after the
reply ended is the `409` above, not a second answer: the same request cannot be ended twice.

## What the counters add up to

`/metrics` reports `totals`: requests served, prompt tokens read, tokens reused from the prefix cache, tokens written,
and the milliseconds spent on each side. Those four counters are the work the machine has done, and they are what
`--totals-file` keeps across a restart — a server that has served 40 million tokens should not report zero because it
was upgraded.

Alongside them, always present, are the prices and the figure they produce: `cost_input_per_million`,
`cost_output_per_million`, `cost_cache_write_per_million`, `cost_cache_hit_per_million` and `cost_usd`. A prompt is
billed in two parts — the tokens it read for the first time at the cache-write rate, the ones the cache already held at
the cache-hit rate — and a cache rate left unset takes the plain input rate, which is what an API without prompt caching
charges. With no rates configured `cost_usd` is `0.0` rather than absent, because a page reads it unconditionally and
"not priced" must not look like a missing field. It is also not a bill: it is what the same tokens would have cost from
a hosted API, at the rates you typed.

`POST /api/pricing` changes the rates on the running server (the server's own page only, `application/json`, and each
field is a non-negative number or `null` to clear it); `POST /api/totals-reset` closes the window, moving the counters'
file to `.prev.json` rather than deleting a record of what was spent.

## What the server keeps about your requests

Nothing, unless you ask. With `--api-monitor` it keeps the last 100 generation requests per model in memory — the
prompt as sent, the answer, the reasoning, the tool calls — for `/api-monitor`, and forgets them at the next restart.
Without the flag no request body is retained and the three routes answer 404. This is a fork decision rather than an
upstream one: an earlier request monitor was removed here on the rule that the server keeps only what its stats page
reads, and it came back opt-in.

## Stopping the server

A stop that lands while replies are running lets them finish, up to 30 s, and refuses new work the moment it
begins. The refusal covers engines too: a load whose start had not reached ready by that moment is not tried again, so
it ends with the stop rather than starting a process nothing is left to close. A second `SIGTERM` or Ctrl+C ends that
wait at once; neither one cancels the stop, which always closes the engine and prints its goodbye. A client therefore
sees one of two things: its own reply, or a 503 for a request that had not started yet. Something that polls for the
process to exit after signalling it should expect up to that window — the conversation it holds is written to disk
inside it.

A weights load that is in progress is not waited out: its engine is closed with the rest, and the thread running it
gets 10 s to notice and say its piece — a second Ctrl+C ends that wait too. That keeps the stop's own line the last thing the server prints; a load the
stop ended is logged as `its load ended with the server`, not as a model that failed to load, though the requests
that were waiting on it still get their 503.
