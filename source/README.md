# LeoX source

The layer's source. It runs Xbox Series console executables on Windows through Direct3D 12. For what each part does, see [docs/architecture.md](docs/architecture.md). The full write-up is on [8a8.dev](https://8a8.dev).

## Build and run

You need Windows 10/11 x64, 32 GB of RAM, an NVIDIA GeForce RTX card, Rust (pinned), the MSVC build tools and a dump of software from your own console.

```powershell
copy leox.example.toml leox.toml      # then set game_dir to your dump's folder, outside this one
.\Get-NVIDIA-DLSS.cmd                 # once: NVIDIA's DLSS files (about 70 MB) from NVIDIA's GitHub
.\Get-AMD-FSR.cmd                     # once: AMD's FSR 3 frame generation (about 30 MB) from AMD's GitHub
cargo build --locked --release -p leox
scripts\play-nvidia.ps1 -Exe <path of your dump's executable> -SeriesS -FrameGen
```

- **Profiles:** `-SeriesS` runs the Series S profile. Without it, the Series X profile runs at 2560x1440.
- **Frame generation:** on by default; `-FrameGen:$false` turns it off. On RTX 20 and 30 cards it uses AMD FSR 3.
- **First run:** shaders are translated as they are met, so the first minutes are slower.
- **In-game keys:** F1 opens the settings menu and F3 the stats panel.

## Copyright and license

Copyright (C) 2026 the LeoX authors. Portions are copyright their respective original authors and are used under the same license.

GPL-3.0-or-later. See [LICENSE](LICENSE) and [../COPYRIGHT](../COPYRIGHT). Third-party MIT notices stay in the files they cover. NVIDIA's DLSS files and AMD's FidelityFX files are not in this repository.
