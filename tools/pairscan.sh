#!/bin/bash
# Disassemble every dumped DXIL and count pair-meeting shaders (u250 binding) and their meetings (2026-12-02).
cd "${1:?usage: pairscan.sh <capture shaders folder> [dxc]}"
out="$PWD/pairscan.txt"; : > $out
for f in *.dxil; do h=${f%.dxil}; [ -f $h.ll ] || "${2:-dxc}" -dumpbin $f -Fc $h.ll >/dev/null 2>&1
  if grep -q 'ResBind { i32 250, i32 250' $h.ll 2>/dev/null; then
    echo "$h meetings=$(grep -c 'waveIsFirstLane' $h.ll) barriers=$(grep -c 'dx.op.barrier' $h.ll) $(grep -m1 -o 'NumThreads=([0-9,]*)' $h.ll)" >> $out; fi; done
wc -l < $out
