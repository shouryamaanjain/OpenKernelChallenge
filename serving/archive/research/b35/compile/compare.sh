#!/bin/bash
# Device code of A (wt-b) vs B (wt-b + in_scope.diff): full cuobjdump -sass text, instruction encodings and addresses
# kept; only the anonymous-namespace hash of the translation unit is normalized (as rig/tmp_compile/sass_cmp.sh).
# Also the cubin ELF images, byte for byte. okc-serve only, GPU hidden.
cd /work/serving/research/b35/compile
export CUDA_VISIBLE_DEVICES=
ok=1
for b in rows8 rows32 full route_rows attention; do
  for d in A B; do
    /usr/local/cuda/bin/cuobjdump -sass $d/$b.o 2>/dev/null | sed -E 's/_GLOBAL__N__[0-9a-f]+_[0-9]+_[A-Za-z0-9_]+_cu_[0-9a-f]+/_ANON_/g; s/N[0-9]+_GLOBAL__N__[A-Za-z0-9_]+E?/_ANON_/g' > $d/$b.sass
    rm -rf $d/elf_$b && mkdir -p $d/elf_$b && (cd $d/elf_$b && /usr/local/cuda/bin/cuobjdump -xelf all ../$b.o > /dev/null 2>&1)
  done
  n=$(grep -c '/\*[0-9a-f]\{4,6\}\*/' A/$b.sass)
  if cmp -s A/$b.sass B/$b.sass; then s="SASS identical ($n instructions, encodings included)"; else s="SASS DIFFERS"; ok=0; fi
  ea=$(cat A/elf_$b/* | sha256sum | cut -c1-16); eb=$(cat B/elf_$b/* | sha256sum | cut -c1-16)
  if [[ $ea == $eb ]]; then e="cubin bytes identical ($ea)"; else e="cubin bytes differ ($ea vs $eb)"; fi
  spill=$(grep -h 'spill' A/$b.log B/$b.log 2>/dev/null | sort -u | head -2 | tr '\n' ' ')
  echo "$b: $s; $e"
done
[[ $ok == 1 ]] && echo "RESULT: device code identical in all five builds" || echo "RESULT: DIFFERS"
