# Ada execution and validation

Adamantium's Ada implementation is in early development. The Linux sm_89 Release build
passes with CUDA 13.0.88, GCC 14.3.1, and warnings as errors. Runtime validation
is incomplete; compilation does not establish numerical correctness. Upstream
measurements in [qwen38-flash-next.md](qwen38-flash-next.md) and the pages beside it are not Adamantium results.

**Whose runs these are.** Everything on this page about `sm_89` — the build, the parity
and race checks that pass, the RTX 4090 numbers the README quotes — is
[nixcat-dev](https://github.com/nixcat-dev)'s, written while they built the port. The fork
that continues it owns no Ada card: it runs `sm_86` daily on an RTX 3080 Ti and a 3060, and
it has not repeated an Ada measurement since. So where a sentence here says a check "passes
on sm_89", read it as someone else's run, on hardware this project can no longer reach,
recorded against the code of the commit that quoted it — not as something verified against
today's build.

CI is not a backstop for any of it. The workflows compile `86;89` with warnings as errors on
Linux and Windows, so a build that breaks Ada fails loudly; but the test step is
`ctest -L cpu`, and the 104 tests labelled `gpu` have never run in CI on either
architecture, because no runner has a card.

## Ampere (sm_86)

`include/basalt/cuda_target.hpp` accepts compute capability 8.6 alongside 8.9;
`CMAKE_CUDA_ARCHITECTURES` takes `86`, `89` or `86;89` (default `89`), anything else is a
configure error. `gpu "auto"` selects every visible Ada or Ampere card; an explicit card of
another capability stops the start. No kernel uses FP8 or FP4 tensor instructions (NVFP4 runs
as integer MMQ), so no weight pack or KV format is excluded on 8.6 by design.

Ampere is not yet validated. The sm_86 build compiles; still open on Ampere hardware:

- Kernel parity tests against the current and CPU reference kernels.
- Decode-path PPL/KLD against the BF16 reference (`basalt-bench --quality`).
- Memcheck of the `cp.async` copy paths.
- Fast paths gated on SM count and their fallback on smaller cards.
- Performance and default tuning for 8 GB-class cards.

### The suite on sm_86, first run

The engine's test suite had never been run on this fork's hardware, because CI has no
GPU: its test step is `ctest -L cpu`, which leaves the `gpu`-labelled tests unrun on either
architecture. They have now been run on the Ampere box — an RTX 3080 Ti and a 3060, power
limits 250 W and 150 W — with the cards to themselves (the production server stopped, 11.9
GiB free on each): **101 of the 103 `gpu` tests pass, 1 skips, 1 fails**, and **all 81
`cpu` tests pass** (1 skip, `ffmpeg_abi_test`).

The same suite run *beside* the serving engine fails 11-12 tests instead, nine of them
`out of memory` at `cudaMalloc`. That difference is the card being full, not the code.

**The one real failure is `prefill_hc_up_mix_test`, and it is a divergence over a band of
widths, not a single one.** With an empty card it does not report `cuBLAS status 7` at all.
The `--widths` sweep (PR #53) run on 2026-12-02 at 250 W / 150 W and again on 2026-12-03 at the
box's present 150 W / 100 W gives the same counts at both caps, in outputs differing from the
two steps:

| T | bf16 | 8-bit copy |
|---|---|---|
| 129 | 184,621 of 1,320,960 | 170,002 |
| 130-135 | 186,032 → 193,292 | 171,325 → 177,915 |
| 140, 148, 156, 160 | 200,754 · 212,021 · 223,868 · 229,251 | 184,836 · 195,060 · 205,882 · 210,808 |
| **161, 168, 176, 184** | 230,635 · 240,771 · 252,225 · 263,870 | 212,078 · 221,463 · 231,936 · 242,500 |
| **185, 186, 187, 188, 189, 190** (probed 2026-12-04 to place the edge) | **0** | **0** |
| **191**, 192, 193, 200, 224, 256, 257, 384, 513, 1024 (and 127, 128, 258, 385, 512, 1025, 4099, 16384, 27798) | **0** | **0** |

So the failing band is **(128, 184]**, and the edge is now placed: every probed width from 129 to
184 differs and **185 is bitwise equal**, as are 186-193 and everything above. That retires four
readings at once: not a chunk tail (513 and 1025 pass),
not "crossing 128" (192 and 257 cross two tiles and pass), not a partially-filled second tile
(191 is 63 rows of the second 128-row tile and it is exact), and not one width. The differing
share is flat at about 14.0 % of bf16 outputs (12.9 % for the 8-bit copy) up to 184 and then
drops to exactly zero: a step, not a gradient, which is what a change in the shape-dependent
path looks like and not what a rounding tail looks like.

**How big the difference is: 2.384e-07, at every failing width, both paths.** Measured on
2026-12-04 at 150 W / 100 W with the probe carrying PR #57's gap column — `129: 2.384e-07
(5.421e-05 relative bf16, 7.942e-05 for the 8-bit copy)` and the identical absolute gap at 135,
140, 152, 160, 168, 176 and 184. That is 2^-22: **one fp32 unit in the last place** at the
magnitudes these rows reach, unchanged across the whole 55-token span of the band: the differing
count grows (184,621 at 129 to 263,870 at 184) only because the product does, the share stays at
14.0 %, and the largest error never moves. (The `max abs 2.864e-07` figure this page used to
quote came from section 2, which compares against the CPU double at `T = 27798` — a width where the
two paths are already equal — so it was never a measurement of the band. It still stands for
`T = 27798` itself, and it is nearly the same number.)

The number separates the two remaining explanations, and it favours the first:

- **The reference moves, not the kernel.** `two_steps` multiplies through
  `cublasGemmEx(..., CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)` (`prefill/gemm.cu`), and `DEFAULT`
  lets cuBLAS choose the algorithm from the shape, so its accumulation order can change with
  `M = T`. The fused kernel fixes one `m16n8k16` chain over `k` from zero, so a different cuBLAS
  kernel means a different sum, not a wrong one. This explains the otherwise odd asymmetry: a
  tile-remainder defect would have to fail at 257, 385 and 1025 too, and each of those ends in a
  one-row partial tile and passes. Predicted gap: ~1e-7 absolute on values of order 1, with both
  paths still inside the CPU double's error.
- **A real defect in `gr_up_mix`.** It lives in `prefill/kernels.cu` (`UM_BM = 128` tokens and
  `UM_BD = 32` columns per block, grid `(N/UM_BD, ceil(T/UM_BM))`, out-of-range token rows
  zero-filled by `cp.async` with a source size of 0). Predicted gap: O(1), and it would also break
  the CPU-double agreement.

**Read against those predictions, the band is the reference moving, not the kernel being wrong.**
2.384e-07 is the ~1e-7 the moving cuBLAS algorithm predicts and not the O(1) a `gr_up_mix` defect
predicts; and the CPU-double agreement holds at every width where that check samples rows the sweep
actually wrote (`rel 2.232e-07` at `T = 27798` on the same binary the same night — the check itself
has a bug when `--widths` ends below `T = 27798`, which PR #66 fixes, and that is the only reason it
appeared to fail). What the band therefore says about the engine is nothing: it says the
`CUBLAS_GEMM_DEFAULT` reference is not shape-stable, which is why the test compares against it
bitwise. The open action is to make that comparison algorithm-stable (pin the cuBLAS algorithm, or
compare with a tolerance and keep the bitwise check only where the algorithms agree) — not to go
hunting in `gr_up_mix`.

The sweep bisected the edge and the result went against the prediction written here earlier:
161, 168, 176 and 184 all differ, and 191 does not. So the boundary is a shape threshold below
the second tile's halfway point rather than a tile remainder, and the bitwise oracle itself is
what needs changing. What remains open is narrow: where inside (184, 191] the band stops, and how
big the gap is. The probe now prints the gap and **no run has reported one yet** — the binary the
nightly tree builds predates that column — so neither explanation above is favoured by evidence.
No cause is claimed before the gap is printed.

Two things this closes. An earlier run beside the server saw
`prefill gemm: cublasGemmEx: cuBLAS status 7` here; that symptom did not reappear on an
empty card, so it was the full card, exactly as suspected — and the allocation-starvation
reading of the failure is now ruled out as well, because with 11.9 GiB free the test fails
the same way on both the current tree and an older one. Identical failure on both trees
means it is not a regression; it has been there since the kernel was written.

That trap is closed. Every `cudaMalloc`, `cudaMemcpy`, `cudaMemset`, stream and event call
in the test now checks its return and exits 2 naming itself, the bytes it asked for and the
card's free/total as read at that moment — so a full card reports which allocation failed
instead of letting cuBLAS answer `status 7` several calls later and send the next reader
after a kernel that was never broken. The wording lives in its own header with its own
GPU-free test (`alloc_check_test`), including the case where `cudaMemGetInfo` fails too: the
line then says the card's memory is unknown rather than printing the zeros the variables
happened to be initialised with.

**`iq_avx512_test` passing on this box used to be a non-result.** It printed `SKIPPED` and
returned 0 whenever `cpu_avx512_ok()` declined, and that gate required VBMI — which this CPU
(Cascade Lake: F/DQ/BW/VL/VNNI and BMI2, no VBMI, no VBMI2) does not have. Its `Passed 0.00 sec`
under `ctest -L avx512` was a green-looking skip, and CI excludes the label entirely
(`ctest -L cpu -LE avx512`).

The gate is now split, because the i-quant and NVFP4 row kernels hold no VBMI instruction:
`cpu_avx512_core_ok()` answers F/DQ/BW/VL/VNNI+BMI2 and `cpu_avx512_ok()` adds VBMI, from one
CPUID probe. With that, the test runs here — the dot-row words hash to their frozen values for
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S and IQ2_S, and `nvfp4_cpu_rows_test`'s AVX-512 modes match a
double reference (max abs 4.1e-07 down, 1.46e-06 gate/up). What did **not** become safe: the Q2_0
rows and the q8_1 quantizer in `expert.cpp` use `vpmultishiftqb` (VBMI), and relaxing one shared
gate for them faults on this CPU — measured, `SIGILL` at `q2_0_gguf_rows_multi`.

So the first bullet above is answered for the suite — 182 of the 184 tests pass on sm_86 with a card to
themselves, and the one failure is a named kernel defect at one width — and the rest of
the list is untouched: no PPL/KLD run against the BF16 reference, no memcheck, no
SM-count fast-path sweep. Nothing on this page's Ada side has been run here at all.

## Execution changes

| Operation | Adamantium implementation | Numerical consequence requiring validation |
|---|---|---|
| MMQ prompt experts | Existing integer MMA tiles, without programmatic dependent launch; all configured formats retained | No arithmetic or tile-selection changes intended. Cross-device equality is not assumed. |
| NVFP4 prompt experts | Integer MMQ at all prompt sizes, not native FP4 tensor instructions | Activations use MMQ's q8_1 rounding instead of E2M1/UE4M3 rounding for long prompts. This changes numerics relative to upstream's native FP4 path. Weight bytes remain in the same format. |
| Dense tensor-core projections and QSA middle | Local async-copy staging and supported integer MMA instructions | Must compare scale application and reduction order to the reference and test token-width invariance. |
| Fused hyper-connection read | Cooperative async copies replace tensor-map transfers; hc8 storage and the unfused implementation remain | Copy/layout equivalence and unchanged arithmetic are design intentions, not measured bitwise identity. Selecting this read instead of the unfused read can change numerics. |
| Fused GDN recurrence and norm | Four column groups in one block, with local shared-memory exchange instead of distributed shared memory | Each rank's arithmetic and the order of norm partials are intended to match the reference. Requires output/state parity and synchronization validation. The separate recurrence/norm path remains. |
| Persistent GDN middle | Not part of the Ada implementation; projections, recurrence, and norm execute as separate kernels | Path selection and reduction order can differ from the upstream persistent path. Evaluate quality rather than assuming identity. |
| Staged GPU expert rows | Cooperative async copies and block barriers replace bulk-copy completion barriers | Weight bytes and row-dot arithmetic are intended to remain unchanged. Validate stage reuse, tail work items, and peer execution. |
| Grouped expert launches | Ordered stream launches replace dependent launches | The existing fused SwiGLU/q8_1 arithmetic remains; validate ordering and exact output. |
| Scalar CPU quantizers and activation parity references | Host compilation disables multiply-add contraction | Q8_K rounds its product to fp32 before integer rounding, matching explicit-rounding SIMD and GPU kernels. This can change scalar quantization compared with a compiler-contracted build; validate exact ties and tiny activations. |
| Weight prefetch | Per-cache-line prefetch replaces bulk prefetch | No model arithmetic changes intended. Profile independently; no speed claim is made. |
| Native GR RMSNorm weight prefetch | Loads gamma values before the original input reduction for supported row widths, then uses them in the output pass; the input accumulation loop is unchanged | `native_gr_norm_parity` matches the previous kernel bitwise and compares against a double-precision CPU reference. Development A/B at 450 W: 2560 columns, baseline→prefetch 2.769→2.493 µs; 4096 columns, 2.615→2.683 µs. Results vary by width; no end-to-end speed claim. Technique follows NInfer Apache-2.0 commit `9954867a`; no source was copied. |
| Native MMQ expert gather and output map | One grouped gather handles each native expert group after waits on its staged slots; identity row destinations are derived from expert bounds instead of a per-run iota buffer | Weight bytes and MMQ arithmetic are unchanged. Grouped/per-expert parity passed; IQ4_XS focused memcheck and racecheck reported zero errors and hazards. A deployed-pack memcheck completed a 511-token prefill and reached verify capture, then timed out without a sanitizer summary; it is incomplete. |
| Shared expert gate/up MMVQ pair | One launch handles two same-format Q8_0 or Q6_K projections over the same Q8_1 inputs; each output uses the existing exact-layout MMVQ row and reduction code | CPU reference and focused GPU parity pass; final-binary deployed-pack greedy check passed 900 tokens across 3 requests. Pair eligibility is restricted to 2–8 columns, exact multi-column mode, and a shared stream; other calls keep the prior launches. One matched development A/B at 450 W used the deployed IQ4_XS pack, profile `c31d790a…`, 7,461 resident slots, CPU share 0.60, PCIe share 0.55, context 262144, int8 KV, spec 4, chunk 32768, seed 1: 4096-token prefill 2777.34→2775.68 ms; decode conversion 152.396→153.537 ms, struct 232.277→234.923 ms, prose 152.182→152.530 ms; struct verify window 17.197→17.003 ms and verify 14.096→13.905 ms (58.15→58.81 tokens/s). This is one development pair with mixed small changes; it does not establish a general speedup. Full-model memcheck is incomplete. BF16 quality comparison is pending because a usable BF16 reference run was unavailable. |
| AVX-512 CPU row kernels on a CPU without VBMI (`--exp avx512_core_rows=1`) | The i-quant (`iq_avx512.cpp`) and NVFP4 (`nvfp4_avx512.cpp`) row kernels are chosen by the core AVX-512 set; the Q2_0 rows, the q8_1 quantizer, the IQ1_S and exact-SwiGLU kernels and the ggml AVX-512 dots stay behind the VBMI check | Off by default, and not bitwise equal to the AVX-2 rows it replaces: the rows match their frozen hashes and a double reference, but a machine with the core set and no VBMI answers differently once they are chosen. PPL/KLD against the BF16 reference and a decode tok/s A/B with the VRAM/peer/CPU split are pending — both need a window with the card to itself, labelled with the power limit. The kernels left on the VBMI gate have no CPU-only test that reaches them. |
| Decode CPU/PCIe miss split (`--exp pcie_balance=1`) | The per-layer fit changes the fixed 1.85 factor to a linear pool-rate factor from 1.85 at 30 GB/s to 0.8 at 12 GB/s; the rounded PCIe share cap rises from 0.60 to 0.95 | Scheduling changes which expert misses run on CPU versus GPU. Expert arithmetic is unchanged, but accumulation order and output numerics may change. BF16 quality validation and Ada performance measurements are pending; no quality or speed claim is made. |
| Draft window policy (`spec::DraftPolicy`) | Runs untimed: a round costs the prior shape of its size, so the lookup-or-MTP choice and the window size follow the drafts' outcomes, never wall-clock round times | The picked windows change, and a window shape moves the adaptive tier's rounds, so output can differ from a build whose policy measured round times. `draft_policy_test` shows identical outcomes picking identical windows at any round times; the end-to-end greedy repeat for one session history is not measured on this hardware yet. |

### 0.3.1 paths

- **Mixed gate/up layers** (`experts.layout` v7: UD-IQ1_S layer 18 is IQ2_S gate with IQ2_XXS up). Each half is decoded in its
  own format by the same row code; the decode glue and the persistent peer kernel have mixed builds, the MMQ prompt slot is
  padded to whole blocks of both types, and the CPU tier runs each half through its type's row kernel. Intended bitwise-equal
  to the uniform kernels; `mixed_gu_parity` passes bitwise on sm_89.
- **Peer prompt share** (`prefill::PeerShare`). The second card computes its experts' prompt rows from staged group buffers
  with the same MMQ formats and the same q8_1 activations the main card writes, then returns the rows. Intended bitwise-equal
  to the main card's rows; upstream's `peer_share_parity` checks the gathered bytes. `peer_share_parity` and
  `peer_experts_parity` need two GPUs and skip on one; not measured on Ada. The FP4 streamed-chunk fallback is not
  carried, so chunks at or above `stream_all_min()` stay on the primary.
- **Glue-path formats** (Q5_K/Q6_K gate/up rows, IQ4_XS gate/up rows, (IQ3_S|IQ4_XS)/Q8_0 pairs). Same row dots and
  accumulation order, fused launches only; `dec_moe_parity --kq` and `native_grouped_parity --glue` pass bitwise on sm_89.
- **Batch K/V streaming** (`kv_stream`'s segment resolve, `--kv-resident` with `--batch`). Same rows through a segment
  cursor; `kv_stream_parity` passes on sm_89.

On the deployed IQ4_XS pack, 64 greedy tokens (prose ids, int8 KV, expert cache 700, swaps 0, one RTX 4090 at 450 W) are
identical between the pre-merge build and this one.

## Prompt memory and peer execution

Integer MMQ sizes intermediate buffers for all routed rows. Large NVFP4 prompt
chunks can therefore require substantially more scratch memory than the native
FP4 implementation; automatic fitting may select a smaller chunk. Validate actual
allocation sizes and long prompts rather than extrapolating from short fixtures.
Only routed-only prompt chunks are shared with the peer; chunks at or above
`stream_all_min()` stay on the primary. Both peer-exclusive streaming and ordinary
peer placement require separate coverage on a second card.

Prompt splitting retains its existing NVFP4 pack-eligibility check using weight
metadata, independently of the removed execution API. Its inherited cost model
and chunk thresholds have not been calibrated for integer MMQ on Ada; neither
split correctness nor its performance benefit has been established.

## Required evidence

The [contribution requirements](../../CONTRIBUTING.md) apply, in particular the
parity test every new or changed kernel needs. Existing kernel and prompt-path
parity tests must pass against the current reference kernels and independent CPU
references, including non-finite output rejection, model geometry, window widths,
and token positions.

Memory, race, initialization, and synchronization checks are required for changed
copy and synchronization paths. Resource and graph-capture behavior must be
verified on the target GPU, not inferred from a successful host test.

The completed port requires decode-path PPL/KLD and top-1 agreement against the
BF16 reference ([method](quality.md#the-bf16-reference)), plus prefill/long-context and
MTP on/off checks. Report the exact
model and fixture identities, pinned expert placement, reference provenance,
configuration, and enforced GPU power limit with results. Do not treat the
short quality fixture as coverage of every prompt path.

The gate is not complete. Kernel parity and memory, race, initialization and
synchronization checks pass on sm_89; end-to-end quality results and performance
claims have not been established. The development measurements taken so far, with
their power limit and configuration, are in the [README](../../README.md#measured-on-ada).
