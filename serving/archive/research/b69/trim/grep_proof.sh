#!/bin/bash
# Grep proof for REVIEW.md (a): who reaches the names the trim removes or changes.
# Run: nice -n 19 bash grep_proof.sh > grep_proof.out 2>&1
S=/home/ubuntu/okc-work/serving
REL=python/sglang/srt/layers/layernorm_sp.py
NAMES='functools|envs|pipelined_row_bytes|_PIPELINE_MIN_PART_BYTES|_PIPELINE_MAX_PARTS|_pipelined_row_bytes|_padding_multiple|_sp_parts|_gather|_scatter|_is_plain_half_linear|_pipelines|_collective_stream|_gather_matmul_into|_matmul_reduce_scatter_into|_eager_gather_matmul_into|_eager_matmul_reduce_scatter_into|_all_gather_into|_reduce_scatter_into|_eager_all_gather_into|_eager_reduce_scatter_into|_zero_output|_SPModelConfig|_sp_config|apply_into'

for T in snap-V7 snap-W5; do
  P=$S/$T/python
  echo "################ $T"
  echo "== 1. every way the module is reached from outside it (import forms)"
  grep -rnE "layernorm_sp import|import sglang\.srt\.layers\.layernorm_sp|layers import layernorm_sp|layernorm_sp as |['\"]sglang\.srt\.layers\.layernorm_sp" "$P" \
    | grep -v "^$P/sglang/srt/layers/layernorm_sp.py:" | sed "s#^$S/##"
  echo "== 2. attribute uses layernorm_sp.<name> outside the module (count name)"
  grep -rhoE "layernorm_sp\.[A-Za-z_][A-Za-z0-9_]*" "$P" --include=*.py \
    | grep -v "^layernorm_sp\.py$" | sort | uniq -c
  echo "== 3. from-imports out of the module (names imported)"
  grep -rn -A4 "from sglang.srt.layers.layernorm_sp import" "$P" | sed "s#^$S/##"
  echo "== 4. dynamic access (getattr/setattr/patch/vars on the module)"
  grep -rnE "getattr\(layernorm_sp|setattr\(layernorm_sp|patch\.object\(layernorm_sp|vars\(layernorm_sp|layernorm_sp\.__dict__|layers\.layernorm_sp\.[A-Za-z_]" "$P" \
    | grep -v "^$P/sglang/srt/layers/layernorm_sp.py:" | sed "s#^$S/##"
  echo "== 5. removed/changed names, word match, all files outside the module (expect none)"
  grep -rnIwE "pipelined_row_bytes|_PIPELINE_MIN_PART_BYTES|_PIPELINE_MAX_PARTS|_pipelined_row_bytes|_padding_multiple|_sp_parts|_is_plain_half_linear|_pipelines|_collective_stream|_gather_matmul_into|_matmul_reduce_scatter_into|_eager_gather_matmul_into|_eager_matmul_reduce_scatter_into|_eager_all_gather_into|_eager_reduce_scatter_into|_all_gather_into|_reduce_scatter_into|_zero_output|_SPModelConfig|_sp_config" "$P" \
    | grep -v "^$P/sglang/srt/layers/layernorm_sp.py:" | sed "s#^$S/##"
  echo "   (end of 5)"
  echo "== 6. configure_sp call sites (keywords passed)"
  grep -rn -A10 "layernorm_sp.configure_sp(" "$P" | sed "s#^$S/##"
  echo "== 7. inside the module: line numbers of each removed/changed name"
  for n in $(echo "$NAMES" | tr '|' ' '); do
    printf "   %-34s %s\n" "$n" "$(grep -nw -- "$n" "$P/../$REL" 2>/dev/null | cut -d: -f1 | tr '\n' ' ')"
  done
  echo "== 8. layout wording in the files $T changes vs base, outside the module"
  CHANGED=$(git diff --no-index --name-only "$S/rig/upstream/base-wt/python" "$P" 2>/dev/null \
    | sed -n "s#^$P/##p" | grep -v "sglang/srt/layers/layernorm_sp.py$")
  echo "   ($(echo "$CHANGED" | wc -l) changed files scanned)"
  for f in $CHANGED; do
    grep -nIiE "block-cyclic|sub-block|pipelined|shard order|contiguous layout|row layout|_sp_parts|end to end" "$P/$f" \
      | sed "s#^#   $f:#"
  done
  echo "== 9. apply_into: definitions and uses"
  grep -rnw "apply_into" "$P" | sed "s#^$S/##"
done
echo "################ base: apply_into already exists upstream"
grep -rnw "apply_into" "$S/rig/upstream/base-wt/python" | sed "s#^$S/##"
