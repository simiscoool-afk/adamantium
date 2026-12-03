# Persistent serving

`Runtime` (`state.hpp`) holds what every model shares: the input, the conversation chain, the slots. `Request`
(`request.hpp`) runs one request's phases in order. A model answers through their virtual calls, which run per request,
per command or per batch window; `Request::decode_loop` (`decode_loop.hpp`) is instantiated once per model, so a window
pays no indirect call. `Flow::next` returns to command dispatch; `Flow::error` ends serving; `Flow::quit` runs shutdown.

| Concern | Implementation |
| --- | --- |
| Lifecycle and shutdown | `runtime.cpp` |
| Command dispatch and scheduling | `commands.cpp` |
| Input framing, tokenization and watchdog | `protocol.cpp` |
| Request order | `request.cpp` |
| Request keys, token ids and grammar | `request_parse.cpp` |
| Prompt limits | `request_image.cpp` |
| Which source holds the prompt's start | `request_restore.cpp` |
| Sampling setup, turn and root parts | `request_prefill.cpp` |
| The window's order | `decode_loop.hpp`, `reply_rows.hpp` |
| Completion, slot admission and reports | `request_finish.cpp` |
| A model that offers only sessions | `session_engine.cpp` |
| Console figures per slot (`STATS`) | `console_stats.hpp`, `commands.cpp` |

Once the server sends `STATS`, the engine also writes `XSLOT` lines on the same channel as `T` and `DONE`:

    XSLOT <slot> <windows> <tokens> <hits> <lookups> <offloaded> <files> <accepted>/<offered>,...

the counts of one engine run in that slot, from its start (the last field has one entry per draft position). `ConsoleStats`
(`console_stats.hpp`) counts them on the host from figures the windows already carry, and `Runtime::stats_tick` writes them
at most twice a second while a window runs and once more when a request ends. Before `STATS` nothing is written at all, and
every call site tests `stats.on` first, so a server that does not read these lines sees exactly what it saw without them.
The expert figures are those of the run's `DONE`. `XMAP`, the expert map's sample, is not produced here yet: this fork has
no sampled expert map to draw the line from.

`Runtime::console_words()` adds `stats=1` to the engine's `INFO` line: the verb is declared by the code that answers it, so
every model that serves through `Runtime` carries the word and a model that overrides `print_info` adds it to its own line.
The server reads it before it sends anything, because a line the engine does not know is a *request* rather than an error:
asking a build without the verb would spend a real prompt on a tally nobody wanted. A server that has read a started
engine's `INFO` and finds no `stats=` does not ask.

A model with its own serving derives from both classes in its own folder; see `src/models/qwen4exp/serve/`.

The protocol text and error paths are shared contracts with the Python server and the benchmark client. A structural
change preserves those contracts and is checked against a frozen engine with fixed expert placement, including batch
slots, cancellation and conversation restoration.
