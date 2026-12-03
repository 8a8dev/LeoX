# LeoX

A compatibility layer that runs Xbox Series console executables on a Windows PC with Direct3D 12. It was tuned on an 8 GB RTX 2080 SUPER. The repository holds the layer's source, a launcher and the measurement scripts.

The full write-up is on [8a8.dev](https://8a8.dev). It covers how the translation works, every measured step, the dead ends and how to test.

## What is here

| Folder | What |
|---|---|
| `source/` | The layer: CPU and system-call emulation, the shader translator, the GPU command translator, the window tiles for 8 GB cards, hitch and copy-back fixes, the one-launch A/B framework and the replay tools. |
| `launcher/` | `run-nv.ps1`: the launcher, with every measured setting explained in comments. |
| `tools/` | The measurement scripts: the one-launch A/B reader (`fineread.py`), GPUView/ETW readers (`etlread2.py`, `etlread3.py`), Nsight GPU Trace readers (`mcp.py`, `ns*.py`), frame-listing stats (`lstat.py`) and a shader scan (`pairscan.sh`). |

## No third-party content

This repository contains no game or console content: no executables, shaders, captures, dumps, keys or firmware. The layer runs only software you have dumped yourself from your own console.

## Build

```
cd source
cargo build --profile diag -p leox --features diagnostics,mimalloc-diag
```

On Windows 10, put the Agility SDK DLLs in a `D3D12` folder next to `leox.exe`.

## Run

```
powershell -File launcher\run-nv.ps1 -GameDir <your dump folder> -Exe <your leox.exe> -Combo -SeriesS -MaxStep 100 -FrameGen
```

## Support

Bitcoin (BTC): `3HHgWDtpRBSpbgxsfaZzE8so8qyeE1zTiM`

## Copyright and license

Copyright (C) 2026 the LeoX authors. See [COPYRIGHT](COPYRIGHT).

LeoX is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed WITHOUT ANY WARRANTY. See [`source/LICENSE`](source/LICENSE).

Parts of `source/` keep their own MIT notices (AMD addrlib, Valve/Mesa opcode tables, BCPack tables). Those notices are in the files they cover and in `source/docs/bcpack-third-party.md`.
