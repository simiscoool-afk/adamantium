// tests/program/cli_sampling_test.cpp - CPU tests: the CLI's sampling flags reach the sampler.
//
// `basalt generate` drives the session through DecodeRequest, whose `sampling` field was never set on this
// path, so every CLI run decoded greedily and `--seed` / `--temperature` were accepted and discarded. The bug
// was invisible from the outside: the run produced text, and it produced the same text either way.
//
// The first group runs the real argument parser, so it fails if a flag stops reaching CommonOptions; the
// second pins what the CLI hands to the engine.
#include "basalt/program/cli_sampling.hpp"

#include "cli/arguments.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::program;
using Sampler = basalt::kernels::SamplerParams;

namespace {

int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "  FAIL %s (line %d)\n", expr, line);
        ++g_fail;
    }
}
#define CHECK(expr) check_impl((expr), #expr, __LINE__)

/// Parse `argv` the way `basalt generate` does and return the sampler it would build.
///
/// "--tokens 1" is the one input the CLI path needs; the subcommand word is not one of
/// parse_options arguments (it rejects "generate"). The adapter is null because no model is loaded
/// yet at the point these flags are read.
Sampler run_of(std::vector<const char*> extra) {
    std::vector<std::string> store = {"basalt", "--tokens", "1"};
    for (const char* a : extra) store.emplace_back(a);
    std::vector<char*> argv;
    for (std::string& s : store) argv.push_back(s.data());   // parse_options takes a plain argv
    CommonOptions o;
    const auto rc = cli::parse_options((int) argv.size(), argv.data(), o, nullptr);
    if (rc.has_value()) {
        std::fprintf(stderr, "  parse_options returned %d for the flags above\n", *rc);
        ++g_fail;
    }
    return cli_sampling_params(o);
}

// ---------------------------------------------------------------- the flags reach the sampler

void seeded_run_samples() {
    const Sampler p = run_of({"--seed", "7", "--temperature", "0.8"});
    CHECK(!p.greedy);
    CHECK(p.seed == 7u);
    CHECK(p.temperature > 0.79f && p.temperature < 0.81f);
}

void seeded_run_carries_the_truncation_defaults() {
    // --seed alone samples; the documented chain still applies top_k 20 / top_p 0.95 to it.
    const Sampler p = run_of({"--seed", "7"});
    CHECK(!p.greedy);
    CHECK(p.top_k == 20);
    CHECK(p.top_p > 0.94f && p.top_p < 0.96f);
    CHECK(p.temperature > 0.99f && p.temperature < 1.01f);
}

void top_k_and_top_p_reach_it_too() {
    const Sampler p = run_of({"--seed", "1", "--top-k", "5", "--top-p", "0.5"});
    CHECK(p.top_k == 5);
    CHECK(p.top_p > 0.49f && p.top_p < 0.51f);
}

// ---------------------------------------------------------------- greedy stays greedy

void a_plain_run_is_greedy() {
    // No --seed, no --temperature: the behaviour every existing script depends on, unchanged by this.
    const Sampler p = run_of({});
    CHECK(p.greedy);
    CHECK(p.temperature == 0.0f);
}

void temperature_zero_overrides_a_seed() {
    // `--temperature 0` asks for the argmax. Honouring the seed instead would answer a request the user
    // explicitly refused, and would make `--seed S --temperature 0` differ from plain greedy for no reason.
    const Sampler p = run_of({"--seed", "7", "--temperature", "0"});
    CHECK(p.greedy);
    CHECK(p.temperature == 0.0f);
    CHECK(p.seed == 7u);   // kept, not used: the greedy path ignores it, and the draw count says so
}

void explicit_greedy_beats_a_temperature() {
    const Sampler p = run_of({"--greedy", "--temperature", "2"});
    CHECK(p.greedy);
    CHECK(p.temperature == 0.0f);
}

// ---------------------------------------------------------------- the mapping is a function of the flags

void same_flags_give_the_same_params() {
    // Reproducibility, stated where the CLI can prove it without a device: the parameters are a pure
    // function of the flags, so two runs of the same command ask the engine for the same draws.
    const Sampler a = run_of({"--seed", "42", "--temperature", "0.7", "--top-k", "40"});
    const Sampler b = run_of({"--seed", "42", "--temperature", "0.7", "--top-k", "40"});
    CHECK(a.greedy == b.greedy);
    CHECK(a.seed == b.seed);
    CHECK(a.top_k == b.top_k);
    CHECK(a.temperature == b.temperature);
    CHECK(a.top_p == b.top_p);
    // ...and a different seed is a different request, or the seed would be decoration.
    const Sampler c = run_of({"--seed", "43", "--temperature", "0.7", "--top-k", "40"});
    CHECK(a.seed != c.seed);
}

void the_cli_does_not_invent_a_draw_number() {
    // The engine numbers the draws itself: `execution.cpp` sets `counter` from the window's first position
    // and the kernel advances it per row, which is what makes one seed give one text at any window width.
    // A counter left at 0 here is that contract visible; if a caller ever starts owning it, this is the
    // place that will have to say why.
    const Sampler p = run_of({"--seed", "7", "--temperature", "0.8"});
    CHECK(p.counter == 0u);
}

}  // namespace

int main() {
    std::fprintf(stderr, "cli_sampling_test:\n");
    seeded_run_samples();
    seeded_run_carries_the_truncation_defaults();
    top_k_and_top_p_reach_it_too();
    a_plain_run_is_greedy();
    temperature_zero_overrides_a_seed();
    explicit_greedy_beats_a_temperature();
    same_flags_give_the_same_params();
    the_cli_does_not_invent_a_draw_number();
    if (g_fail != 0) {
        std::fprintf(stderr, "cli_sampling_test: %d failures\n", g_fail);
        return 1;
    }
    std::fprintf(stderr, "  ok\n");
    return 0;
}
