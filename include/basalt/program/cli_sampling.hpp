// include/basalt/program/cli_sampling.hpp - the sampler a one-shot `basalt generate` decodes with.
//
// The CLI path drives a session through DecodeRequest, whose `sampling` field is optional and whose absence
// means greedy.  That default is silent: a run that passes `--seed` and `--temperature` and gets the argmax
// back looks exactly like a run whose flags were honoured, so the parameters are built here, in a header with
// no device dependency, where the mapping from flags to sampler can be tested on any machine.
#pragma once

#include "basalt/kernels/sampler.hpp"
#include "basalt/program/options.hpp"

namespace basalt::program {

/// The SamplerParams for one CLI generate run.
///
/// Greedy in two cases, and both are load-bearing: no `--seed` was given (`CommonOptions::greedy` is the
/// default, so a plain run is unchanged by this), or `--temperature 0`, which asks for the argmax whatever
/// the seed says.  Otherwise the flags pass through to the sampler untouched.
///
/// `counter` is deliberately left alone.  The engine keys Philox on the draw's own position, not on a caller's
/// count: `src/models/qwen4exp/decode/verify/execution.cpp` sets `sp.counter` from the window's first position
/// and the kernel advances it per row (`sampler.cu`, `philox_uniform(p.seed, p.counter + t)`), so a value set
/// here would be overwritten rather than honoured.  Setting one would suggest the CLI owns a numbering the
/// engine has already assigned.
inline kernels::SamplerParams cli_sampling_params(const CommonOptions& o) {
    kernels::SamplerParams p;
    p.greedy = o.greedy || o.temperature <= 0.0f;
    p.seed = o.seed;
    p.top_k = o.top_k;
    p.top_p = o.top_p;
    p.temperature = p.greedy ? 0.0f : o.temperature;
    return p;
}

}  // namespace basalt::program
