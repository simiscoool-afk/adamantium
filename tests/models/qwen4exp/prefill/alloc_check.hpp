// tests/models/qwen4exp/prefill/alloc_check.hpp - what a failed CUDA call in a test has to say before it stops
//
// Every cudaMalloc and cudaMemcpy in prefill_hc_up_mix_test used to ignore its return. On a card that was full the
// first visible symptom came several calls later, as `prefill gemm: cublasGemmEx: cuBLAS status 7` — which reads as
// "the kernel is broken" and sends you after the kernel. That detour cost a week; docs/precision/ada.md records the
// symptom. So each allocation and copy in that test is now named, checked, and reported with the size it asked for
// and the memory the card actually had at that moment.
//
// The wording lives here, apart from the CUDA calls, for one reason: it can be tested with no GPU at all. An
// out-of-memory report that omits the call, or invents "0 MiB free" when cudaMemGetInfo also failed, is the same
// trap wearing a different hat.
#pragma once

#include <cstddef>
#include <string>

namespace testutil {

// One failed CUDA call, as a single line. `stmt` is the call as written in the source, `bytes` what it asked for,
// `why` the CUDA error string, and `free_b`/`total_b` what cudaMemGetInfo reported — pass 0 for both when it did not
// answer, which the message then says out loud instead of printing numbers that were never measured.
inline std::string cuda_failure_text(const char* stmt, size_t bytes, const char* why, size_t free_b, size_t total_b) {
    std::string out = "CUDA call failed: ";
    out += (stmt != nullptr && *stmt != '\0') ? stmt : "(unnamed call)";
    out += ": ";
    out += (why != nullptr && *why != '\0') ? why : "(no error string)";
    out += ", asked for " + std::to_string(bytes) + " bytes";
    if (total_b > 0) {
        out += "; card had " + std::to_string(free_b / (1024u * 1024u)) + " MiB free of " +
               std::to_string(total_b / (1024u * 1024u)) + " MiB";
    } else {
        out += "; cudaMemGetInfo gave no reading, so the card's memory is unknown (it may be gone)";
    }
    return out;
}

}  // namespace testutil
