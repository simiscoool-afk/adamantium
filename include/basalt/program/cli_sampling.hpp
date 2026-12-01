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
/// `counter` is deliberately left alone: the engine numbers the draws itself. The verify stage sets it to the
/// window's first position, and the sampler advances it one per row — `include/basalt/kernels/sampler.hpp`
/// documents `counter` as the absolute draw index of row 0 — so a value set here would be overwritten rather than
/// honoured. Setting one would imply the CLI owns a numbering the engine has already assigned.
///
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
