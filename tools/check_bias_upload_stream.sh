#!/usr/bin/env bash
# A request's bias is read by the sampler, which runs on the verifier's draw stream. That stream is created non-blocking,
# so it has no ordering with the legacy default stream a plain cudaMemcpy uses: a draw already queued would read the
# buffer half written, or still holding the previous request's values. Every copy of a bias buffer therefore has to
# name the stream it is ordered on (cudaMemcpyAsync with the draw stream). This fails on a cudaMemcpy whose source or
# destination is a bias buffer. Setup-time copies of other buffers are not bias and are not checked; tests are exempt.
set -euo pipefail
cd "$(dirname "$0")/.."

pattern='\bcudaMemcpy\([^,;]*[Bb]ias'

if ! hits=$(git grep -nE "${pattern}" -- src include); then
  echo "bias uploads are ordered: every copy of a bias buffer names a stream"
  exit 0
fi

echo "A bias buffer copied without naming a stream is unordered against the sampler that reads it."
echo "Use cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, <the draw stream>) instead."
echo
echo "${hits}"
exit 1
