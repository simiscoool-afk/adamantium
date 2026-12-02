// tests/models/qwen4exp/prefill/alloc_check_test.cpp - the out-of-memory report is part of the fix (CPU only, no GPU)
//
// prefill_hc_up_mix_test now names every cudaMalloc/cudaMemcpy and dies with the size it asked for and the memory the
// card had, instead of letting cuBLAS report status 7 a few calls later. This checks that report, on purpose, with no
// CUDA anywhere in sight: the message is the deliverable, and a message nobody can read leaves the original trap in
// place — a week lost to a kernel that was never broken. See alloc_check.hpp for why the wording is separable.
#include "alloc_check.hpp"

#include <cstdio>
#include <string>

namespace {

int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

const std::string kOOM =
    testutil::cuda_failure_text("cudaMalloc((void**) &gated, (size_t) TM * D * 4)", 616038400, "out of memory",
                                512ull * 1024 * 1024, 12288ull * 1024 * 1024);

}  // namespace

int main() {
    // 1. the three things that turn "cuBLAS status 7" into a five-second diagnosis: which call, what it asked for,
    //    and what the card had. Anything less and the next reader is back at the kernel.
    expect(kOOM.find("cudaMalloc") != std::string::npos, "the message names the call that failed");
    expect(kOOM.find("out of memory") != std::string::npos, "the message carries the CUDA error string");
    expect(kOOM.find("asked for 616038400 bytes") != std::string::npos, "the message carries the size requested");
    expect(kOOM.find("512 MiB free of 12288 MiB") != std::string::npos, "the message carries free and total, in MiB");
    expect(kOOM.find('\n') == std::string::npos, "one failure is one line, so it survives a log tail");

    // 2. cudaMemGetInfo can fail too — and then the honest answer is "unknown". Printing the zeros we happened to
    //    initialise would blame the card for a number we never read.
    const std::string noread = testutil::cuda_failure_text("cudaMemcpy", 4096, "invalid argument", 0, 0);
    expect(noread.find("no reading") != std::string::npos, "a missing memory reading is stated, not hidden");
    expect(noread.find("0 MiB free") == std::string::npos, "it invents no free memory");
    expect(noread.find("cudaMemcpy") != std::string::npos && noread.find("4096 bytes") != std::string::npos,
           "the call and the size still appear when the card is unreadable");

    // 3. no blank fields. A message that reads "CUDA call failed: : , asked for 0 bytes" gets skipped, and a
    //    skipped failure line is how this bug survived a week.
    const std::string blank = testutil::cuda_failure_text("", 0, "", 0, 0);
    expect(blank.find("(unnamed call)") != std::string::npos, "an unnamed call is still reported as such");
    expect(blank.find("(no error string)") != std::string::npos, "a missing error string is named, not left blank");

    // 4. the byte-to-MiB conversion floors rather than rounding up: a card with 1 byte free is not a card with
    //    1 MiB free, and the whole point of the number is to judge how far short the request fell.
    const std::string floor = testutil::cuda_failure_text("cudaMalloc", 1, "out of memory", 3ull * 1024 * 1024 + 1,
                                                          4ull * 1024 * 1024 * 1024);
    expect(floor.find("3 MiB free of 4096 MiB") != std::string::npos, "MiB figures floor, so they never overstate");

    if (g_fail == 0) {
        std::printf("alloc_check: ok, a CUDA failure names its call, its size and the card state\n");
        return 0;
    }
    std::printf("alloc_check: %d failure(s)\n", g_fail);
    return 1;
}
