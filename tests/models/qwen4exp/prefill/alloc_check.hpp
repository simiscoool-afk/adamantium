// tests/models/qwen4exp/prefill/alloc_check.hpp - the failure line of a checked CUDA call
//
// One line, carrying the call as written, the bytes it asked for, and the card's free/total as read at that moment.
// If cudaMemGetInfo itself failed the line says the memory is unknown: a variable's initial 0 is not a measurement,
// and reporting it as one would blame the card for a number nobody read.
//
// The wording lives apart from the CUDA calls so that it can be tested with no GPU in sight.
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
