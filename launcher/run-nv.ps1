# LeoX launcher (public copy). Set -GameDir (or LEOX_GAME_DIR) to your own console dump's folder, and -Exe to the
# leox.exe you built from ../source (the build paths below are the ones used while testing; -Exe overrides them).
# Example: powershell -File run-nv.ps1 -GameDir D:\game -Exe D:\LeoX\source\target\diag\leox.exe -Combo -SeriesS -MaxStep 100 -FrameGen
# LeoX + our ports: worktree <tools folder>\leox-nv, branch nv-local,
# exe target-nv\diag. Ported: Win10 Agility fix, ray-tracing skinning skip, RT_MISS (glitter), port-constants ordering
# (popping), pipeline waits, card compare join, compacted change lists, save-version fix, port's optimizer (opt-in).
# Started with `run` and the same switches its own `leox play` sets (apps/leox/src/play.rs): under `play` the saves
# were not read in-game ("No saved games", 2026-11-27); every `run` test loaded them. DLSS Quality through Streamline.
# Series S + DLSS at the test checkpoint: ~62-64 ms; with -Fast ~52-58 ms.
# Run from anywhere: powershell -File <tools folder>\run-nv.ps1 [-SeriesS] [-Fast]
#   -SeriesS  the Series S profile (faster, softer; without it Series X at native 2560x1440)
#   -Fast     port's shader optimizer passes (LEOX_SHADER_OPT=1983): ~6-10 ms faster, picture not yet checked.
#   -Floor <n> the least indirect light indoors (LEOX_AMBIENT_FLOOR; an earlier fork used 0.05, then dropped it for nights)
#   -Old      the previous exe and cache (leox-nv, cache-nv), without the 20 recovered shaders
#   -Dlss <m> DLSS mode: quality (default), balanced, performance, ultraperformance, dlaa, off
# Since 2026-11-28 it runs the nv-wide build (worktree leox-nvw, exe target-nvw\diag, cache cache-nvw): the same plus
# LEOX_WAVE_WIDE_ONLY, which brings back 20 of the 27 compute shaders this build used to drop (WW1/WW0: same speed,
# no device loss). Its cache was warmed with -Fast's switches, so -Fast starts warmest.
#   -FrameGen AMD FSR 3 frame generation (merged into nv-wide 2026-11-28): run FG1 at the
#             save showed "11 fps (frame gen 22 fps)": twice the frames on screen, ~10 ms more per rendered frame and
#             a little more input lag. Needs AMD's two DLLs in %LOCALAPPDATA%\leox\amd-fidelityfx (downloaded).
param([string]$GameDir = $env:LEOX_GAME_DIR, [string]$Root = $PSScriptRoot, [switch]$SeriesS, [switch]$Fast, [string]$Floor = '', [switch]$Old, [string]$Dlss = 'quality', [switch]$FrameGen, [switch]$Next, [string]$MaxStep = '', [switch]$Combo, [switch]$Nvidia, [switch]$Preload, [switch]$PreloadOnly, [switch]$Today, [string]$Exe = '', [string]$Extra = '')
# -Exe <path>: run that leox.exe instead of the one picked below. -Extra 'K=V;K=V': set last, over everything
# (tests in a normal window, e.g. a one-launch LEOX_AB). Both empty = the launcher as before.
# -Today (2026-12-01 night): -Combo on target-stack12 with EVERYTHING built on 2026-12-01 switched on, the measured
# losses included: see the -Today block below. Without -Today: stack11 as before.
if ($Today) { $Combo = $true }
Get-ChildItem Env: | Where-Object { $_.Name -like 'LEOX_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
# -Nvidia (2026-11-29 night): the newest upstream build (nvidia/main 41adb5516) exactly as they ship it,
# built from source with our native flags (worktree leox-nvlatest, exe target-nvlatest). Run through its own
# `leox play` (its own switch set); only the folders (game, saves = data-play, its own cache, DLSS files) are ours.
# Series S + DLSS Performance like -Combo, unless -Dlss is given.
if ($Nvidia) {
  $env:LEOX_GAME_DIR = "$GameDir"
  $env:LEOX_DATA_DIR = "$env:LOCALAPPDATA\leox\data-play"
  $env:LEOX_CACHE_DIR = "$env:LOCALAPPDATA\leox\cache-nvlatest"
  $env:LEOX_STREAMLINE_DIR = "$env:LOCALAPPDATA\leox\nvidia-sdk\Streamline\bin\x64"
  $mode = if ($PSBoundParameters.ContainsKey('Dlss')) { $Dlss } else { 'performance' }
  # (2026-11-30: worktree moved to nvidia/main e1251c319 and rebuilt native/LTO into the same target-nvlatest.)
  "LeoX e1251c319 (their play settings), DLSS $mode; first start builds its own shader cache."
  # -Preload: their own "make every shader before the title starts" (first start; a while, maybe long).
  $more = @(); if ($Preload) { $more += '--preload' }
  & "$Root\leox-cpuprep\target-nvlatest\diag\leox.exe" play "$GameDir\game_scarlett_master.exe" --series-s --dlss $mode @more
  return
}
$set = [ordered]@{
  LEOX_GAME_DIR = "$GameDir"
  LEOX_CACHE_DIR = "$env:LOCALAPPDATA\leox\cache-nv"
  # Its own clean copy of the saves (the shared folder's profile has two empty version folders it cannot remove).
  # data-play: made by a normal PowerShell (2026-11-27). The title's process does not see, in folder listings,
  # entries some other processes created (save probe: committed=[] beside a present v63), so saves must be copied from a normal PowerShell.
  LEOX_DATA_DIR = "$env:LOCALAPPDATA\leox\data-play"
  LEOX_THIN='1'; LEOX_JOIN_PARTS='8'; LEOX_RELAY='2'; LEOX_RELAY_COPY='1'; LEOX_WIDE_BACK='1'
  LEOX_CARD_REHASH_RUNS='1'; LEOX_JOIN_COPIES='1'; LEOX_CARD_STEPS='2'; LEOX_CARD_AWAKE='0'
  LEOX_CARD_BUFFERS_MIN_KB='64'; LEOX_INDIRECT_WINDOW='1'; LEOX_INDIRECT_BATCH='2'; LEOX_UPLOAD_AHEAD='1'
  LEOX_SHOW_AFTER='1'; LEOX_MAP_THREADS='1'; LEOX_WC_NO_BACK='1'; LEOX_WC_NO_BACK_MIN_KB='1024'
  LEOX_SOFT_VIEWS='copies'; LEOX_TEXTURE_POOL='1'; LEOX_RIPE_BLOCKS='0'; LEOX_TEXTURE_NO_WAIT='1'
  LEOX_TEXTURE_CATCHUP='0'; LEOX_TEXTURE_STAGE_MS='16'; LEOX_LEVELS_ON_DEMAND='0'; LEOX_PRELUDE_UPLOADS='1'
  LEOX_SHOW_NEW_LATER='1'; LEOX_POOL_SMALL='0'; LEOX_TABLED_REREAD='1'; LEOX_QUEUE_HOST_TEXTURES='0'
  LEOX_HEAP_SYNC_FIRST='1'; LEOX_SYNC_IN_PLACE='1'; LEOX_SPANS_QUICK='1'; LEOX_SYNC_FINE='1'
  LEOX_HEAP_SYNC_AT_SUBMIT='1'; LEOX_AMBIENT='0.8'; LEOX_AMBIENT_AIR='1.5'; LEOX_AMBIENT_SPECULAR='1'
  LEOX_EARLY_DEPTH='1'; LEOX_LEAVE_OUT='02384a60fda6f2d0,731a39171b568298'; LEOX_PIPELINE_BOOK='1'
  LEOX_FRAME_INTERVAL_US='1000'; LEOX_RT_MISS='1'
  LEOX_DLSS='1'; LEOX_DLSS_MODE=$Dlss; LEOX_STREAMLINE_DIR="$env:LOCALAPPDATA\leox\nvidia-sdk\Streamline\bin\x64"
}
if ($Dlss -eq 'off') { $set.LEOX_DLSS = '0' }
if ($FrameGen -and -not $Old) {
  $set.LEOX_FSR_FRAMEGEN = '1'; $set.LEOX_FRAMEGEN_X = '2'
  # The game's process does not see files some other processes wrote (same as the saves): its log said the DLL "is missing"
  # beside a present file. A copy made by this script (a normal PowerShell) is seen.
  $ffx = "$env:LOCALAPPDATA\leox\amd-fidelityfx-play"
  if (-not (Test-Path "$ffx\amd_fidelityfx_framegeneration_dx12.dll")) {
    $src = "$env:LOCALAPPDATA\leox\amd-fidelityfx"
    New-Item -ItemType Directory -Force $ffx | Out-Null
    Copy-Item "$src\*" $ffx -Force
  }
  $set.LEOX_FIDELITYFX_DIR = $ffx
}
$exe = "$Root\leox-nv\target-nv\diag\leox.exe"
if (-not $Old) {
  $exe = "$Root\leox-nvw\target-nvw\diag\leox.exe"
  $set.LEOX_CACHE_DIR = "$env:LOCALAPPDATA\leox\cache-nvw"
  $set.LEOX_WAVE_WIDE_ONLY = (Get-Content "$Root\test\wave-wide-list.txt" -Raw).Trim()
}
# -Next: nv-next (2026-11-28) = latest LeoX 63b902fe1 + our ports; its own cold cache (first start compiles).
if ($Next) {
  $exe = "$Root\leox-nvx\target-nvx\diag\leox.exe"
  $set.LEOX_CACHE_DIR = "$env:LOCALAPPDATA\leox\cache-nvx"
}
$console = 'series-x'
if ($SeriesS) { $console = 'series-s' } else { $set.LEOX_NATIVE_1440P = '1' }
if ($Fast) { $set.LEOX_SHADER_OPT = '14271' }  # 1983 + the p2-sh2 passes (4096, 8192); 1983 alone would drop them
if ($Floor) { $set.LEOX_AMBIENT_FLOOR = $Floor }
# -MaxStep 100 (or 83, 125): game time per frame may exceed the title's 66.7 ms cap, so the game no longer runs in
# slow motion below 15 fps (nv-step build = nv-wide + this patch; same cache as nv-wide).
if ($MaxStep) {
  $exe = "$Root\leox-step\target-step\diag\leox.exe"
  $set.LEOX_CACHE_DIR = "$env:LOCALAPPDATA\leox\cache-nvw"
  $set.LEOX_WAVE_WIDE_ONLY = (Get-Content "$Root\test\wave-wide-list.txt" -Raw).Trim()
  $set.LEOX_MAX_STEP_MS = $MaxStep
}
# -Combo (2026-11-28): all small wins in one (worktree leox-combo, branch combo = nv-step + cpu30 diagnostics +
# LeoX's two-computed-terms translator fix, lock-free nothing_new, per-draw fast paths, fence fixes).
# On: the ViewPool-NC compare skip (CB1: 80.8 -> 73.4 ms mean, same launch) and WIDE_SPIN=200. NOT on: SCOPED_GROUPS
# (white frames in CB1). Its picture is checked only by captures, not in play: use with -MaxStep as before if wanted.
if ($Combo) {
  # Since 2026-11-29: the cpu-prep build (worktree leox-cpuprep, branch cpu-prep = combo + census view lookups
  # bounded (CS1 ~-1 ms) + A/B-able CPU switches). Same shader cache as combo.
  # Since 2026-11-29 night: vb-port/tiled + hot-window switch (branch hotwin in leox-vbport), built to
  # target-hotwin: windows on the card (VW2: ~-6..-7 ms vs none at matched draws), THIN_BAKE.
  # target-hotwin3 (2026-11-29 late) = hotwin2 + LeoX b987e9958: pipelines whose static samplers were
  # primed are kept in the library. Old build rebuilt ~1,780 every start (6.5 min of 80-145 ms frames with
  # dropped draws); LB2: 25 left at start, 0 on reaching the world. The FIRST start with it still builds them once.
  # target-gpuwins (2026-11-29 late) = hotwin3 + VI-BR 830124263 ported (branch gpuwins 4275415a4): our compare
  # and hash passes over card copies as one dispatch per list. TB1 vs TB0: 450 -> 25 dispatches a frame,
  # 5-6k draws 58.0 -> 54.8 ms, median 58.9 -> 56.0, picture clean.
  # target-ring (2026-11-29 evening) = gpuwins 4275415a4 + dynamic_slots honours LEOX_DYNAMIC_SLOTS on
  # NVIDIA (fork fix a6f6279b52a/d7c2d8a7f54). 393,216 slots: no draws dropped for want of table slots
  # (262k dropped some), p90 77.6 -> 74.0, prep -1.6 ms at 5-6k draws (RG1 vs RG2). Back: target-gpuwins.
  # target-ring-native = the same code built with -C target-cpu=native, fat LTO, codegen-units 1 (the
  # NB0/NB1 "keep" rule the gpuwins build had lost). NR1 vs NR2 at 5-6k draws: 65.0 -> 64.3 ms, prep
  # 33.3 -> 31.6. Back: target-ring.
  # target-ring2-native (2026-11-29 night) = branch ring-play 8bb4b6af2 in leox-ring, native/LTO:
  # + LEOX_COPY_ALL_WIDE (submission sends copied on several threads: submit thread -0.65 ms) and
  # constant records skip the listed-view lookup. RN1-RN4 alternated (HAGS off): 5-6k draws 57.4/57.7 ->
  # 57.0/57.0 ms, no crashes. Back: target-ring-native without LEOX_COPY_ALL_WIDE.
  # target-ringports-native (2026-11-30) = ring-play + LeoX ports (branch ring-ports a5d095601 in leox-ring:
  # wave64 folding = water/shoreline block fix, tree-flashing memory fix, CPU write-watch/copy fixes). PO3 vs PO1:
  # median 57.0 -> 53.8, 5-6k draws 55.6 -> 53.3, 9.5-12k 68.3 -> 65.1; green shoreline blocks gone. Back: target-ring2-native.
  # target-p2-native (2026-11-30) = ring-ports 29c91e2b1 = a5d095601 + the 7 p2 port branches (LeoX
  # 41adb5516..84bd61e2c: shader folding/ISA fixes, DXIL optimizer, lazy card compare + UAV fold + wait share + table
  # same + scoped barriers, submission/copy path, write-watch/shadow/locks, picture glitch fixes, mimalloc), native/LTO.
  # Not measured: judged in play. First start rebuilds shaders (translator changed). Back: target-ringports-native.
  # target-stack-diagmim (2026-11-30) = p2-native + lds2 (Hydra split_lds barrier elision, needs SHADER_OPT bit
  # BARRIERS) + LEOX_OVER_BUDGET_IDLE_MS memory guard, built --features diagnostics,mimalloc-diag: mimalloc instead
  # of copystat's counting allocator (diagnostics builds had mimalloc compiled OUT). House A/B: SD (counting) 54.8 ms,
  # prep 42.2 -> SDM (mimalloc) 49.3 ms, prep 30.1; no-diagnostics SN ~ SDM. Branch lds2 ef93d2389 in leox-lds2.
  # First start rebuilds shaders (translator changed). Back: target-p2-native (and drop SHADER_OPT / OVER_BUDGET below).
  # target-stack2 (2026-11-30) = target-stack-diagmim + LEOX_RETIRE_BATCH (branch lds2 c357a7a03, native/LTO,
  # diagnostics+mimalloc). RB0 vs RB1 at the house: recording threads 279-443 -> 262-298 ms/frame, prep 28.0 -> 25.9
  # (5-6k draws), p90 84.0 -> 64.6. Back: target-stack-diagmim (and drop LEOX_RETIRE_BATCH).
  $exe = "$Root\leox-cpuprep\target-stack2\diag\leox.exe"
  $set.LEOX_RETIRE_BATCH = '1'
  # target-stack3 (2026-11-30) = target-stack2 + LEOX_LOG_ASYNC (lds2 46a46b5ed): log lines written by a writer
  # thread, not the game thread. LA0 vs LA1 (house): prep 27.9/28.2/43.2 -> 26.3/26.5/37.7 ms (5-6k/6-7k/9.5-12k
  # draws), recording threads 403-435 -> 299-305 ms/frame; frame flat (card-bound). Back: target-stack2, drop the switch.
  $exe = "$Root\leox-cpuprep\target-stack3\diag\leox.exe"
  $set.LEOX_LOG_ASYNC = '1'
  # target-stack4 (2026-11-30, lds2 up to the label-wake commit) = target-stack3 + today's switches, added at the
  # user's request. All exact; house runs: MWAITX_SLEEP prep ~1 ms lower (MS2/MS3), the others frame-flat
  # (JN64, TF1, AP1). Audio decoding moves to its own thread (APU_ASYNC): listen for glitches. The losers
  # (UPLOAD_COPY_QUEUE, SEND_BAR, SEND_SKIP_SAME) stay off. Back: target-stack3, drop these four.
  $exe = "$Root\leox-cpuprep\target-stack4\diag\leox.exe"
  $set.LEOX_MWAITX_SLEEP = '1'   # the title's fence wait sleeps (only that function), label writes wake it
  $set.LEOX_SEND_JOIN_KB = '64'  # sends <64 KiB apart in copies no shader writes go as one copy (-25% copies)
  $set.LEOX_TELL_FIRST = '1'     # the landing tells the title before freeing landed lists' tables
  $set.LEOX_APU_ASYNC = '1'      # Opus audio decoded on a worker thread, as the console's audio chip does
  # target-stack5 (2026-11-30 night, worktree leox-menu, branch lds2-menu) = target-stack4's tree + TEXBACK_AFTER +
  # the mod menu (an earlier mod menu 0017-0019, GPL-3.0; F4) + menu fixes: AVX2 compares for copy-back runs and
  # refreshed pages, batched dirty pages / binary-searched landed pages, grey stand-ins instead of green/black textures
  # and an 8 GB render-target settle point, working-set trim when < 8 GB RAM is free (LEOX_TRIM_BELOW_MB).
  # Back: target-stack4 and drop the three switches below.
  # 2026-11-30 night: went back to the previous build (stack5 showed green textures in the city,
  # VRAM over budget). stack5 lines kept commented out:
  # $exe = "$Root\leox-cpuprep\target-stack5\diag\leox.exe"
  # $set.LEOX_MOD_MENU = '1'
  # $set.LEOX_TEXBACK_AFTER = '1'
  # $set.LEOX_FIRST_NOTHING = '1'
  # target-stack7 (2026-12-01, worktree leox-evict, branch lds2-evict 79ee8c8702) = stack4's tree + fork ports:
  # copy-back skip for buffers the CPU never touches (potatoe0100 back watch; AB2 -1.93, PC1 -2.39 ms at matched
  # draws, picture clean both sides), texture copy-back read-back buffers reused (Steenax6), list copy sources pooled
  # , slot-eviction port and mod menu present but off. Back: comment these lines out (stack4 above).
  $exe = "$Root\leox-cpuprep\target-stack7\diag\leox.exe"
  $set.LEOX_BACK_WATCH = '1'
  $set.LEOX_UNREAD_NO_BACK = '1'
  $set.LEOX_UNREAD_NO_BACK_AFTER = '10'
  # target-stack8 (2026-12-01 night, lds2-evict 0afa7cbe2c) = stack7 + 8A8 Part B stage 1 (crates/leox-gpu/src/e8a8.rs):
  # windows of title memory are slots of reserved buffers, each 64 KiB tile at home (PC memory) or on the card by use.
  # EB2 vs TL1 (house): median 48.6 vs 48.7 ms, submit thread 27.6 vs 35.5 ms/frame, windows on the card 629 vs
  # 1,024 MB (VRAM 6,856 vs ~7,000), picture clean, 0 exceptions. Back: comment out these two lines (stack7 above).
  # OFF again 2026-12-01 night: a city play (nv-20261201-132248.log) lost the device 2 s after 8A8 made a
  # SECOND 4 GiB reserved buffer (windows passed 4 GiB in the city), and textures popped in and out. Being fixed.
  # $exe = "$Root\leox-cpuprep\target-stack8\diag\leox.exe"
  # $set.LEOX_8A8 = '1'
  # target-stack9 (2026-12-01, lds2-evict 8146d094bf = stack8 + budget-aware pool + one reserved buffer per window +
  # hysteresis at 95%/92%) with 8A8 on. Mart save, launcher-exact base, warm cache: MB2 vs MB1 (stack7) median 44.0 vs
  # 46.4 ms, 4-5k draws 45.0 vs 46.7, 5-6k 45.9 vs 48.1, p90 49.7 vs 56.0; VRAM 6,994 MB, 0 looks over 95%, 0 exceptions,
  # no device removal, picture clean (cap-MB2). Back to stack7: comment out these two lines.
  $exe = "$Root\leox-cpuprep\target-stack9\diag\leox.exe"
  $set.LEOX_8A8 = '1'
  # target-stack10 (2026-12-01, lds2-evict 0e15fef061 = stack9 + c299a5579b + 0e15fef061): LEOX_8A8_LEAN_KEEP (the
  # 8A8 pool keeps only 128 MB ahead from textures, not its whole unclaimed room: a city play had textures
  # popping black; LK1 mean -1.24+/-1.42, p90 -2.25+/-1.98) and LEOX_KEEP_SMALL (small per-list buffers and list
  # scratch reused, not made again with a blocking residency wait: KS1 ~25% fewer blocking waits, frame same).
  # Picture clean (cap-KS1). Back to stack9: comment out these three lines.
  $exe = "$Root\leox-cpuprep\target-stack10\diag\leox.exe"
  $set.LEOX_8A8_LEAN_KEEP = '1'; $set.LEOX_KEEP_SMALL = '1'
  # target-stack11 (2026-12-01, lds2-evict 8be6b71406 = stack10 + LEOX_METER_ASIDE: the once-a-second report off the
  # title's present thread; MT1 one-launch A/B mean -1.56+/-1.60 ms, 0 exceptions). Back to stack10: comment out these two lines.
  $exe = "$Root\leox-cpuprep\target-stack11\diag\leox.exe"
  $set.LEOX_METER_ASIDE = '1'
  # -Today: target-stack12 (lds2-evict 2e49342a35 = stack11 + all of 2026-12-01's switches) with them ON. Measured:
  # COMPARE_TABLE_CAPTURE +6.5..9 ms (CA1/CA2), LEGACY_CHAIN ~+1 ms (replay; exact; first start re-translates every
  # shader and rebuilds pipelines), LIST_SPLIT +3.6 ms (LS1; stable), STRIDES_CARD ~flat (SC1). Played by our
  # choice to feel them; back to stack11: start without -Today.
  if ($Today) {
    $exe = "$Root\leox-cpuprep\target-stack12\diag\leox.exe"
    $set.LEOX_COMPARE_TABLE_CAPTURE = '1'
    $set.LEOX_LEGACY_CHAIN = '1'
    $set.LEOX_LIST_SPLIT = '1'
    $set.LEOX_STRIDES_CARD = '1'
  }
  # The diagnostics memory-map walk (copystat) ran every ~31 s for 1.1-1.6 s over 300k+ regions and holds up the
  # game's memory calls while it runs: it lined up with nearly every slow stretch in the 11-30 city log. Off in play.
  $set.LEOX_MEMORY_MAP = '0'
  if (-not $Fast) { $set.LEOX_SHADER_OPT = '1983' }  # (-Fast's 14271 has the BARRIERS bit too)
  $set.LEOX_OVER_BUDGET_IDLE_MS = '1000'
  # Ported (p2-card / p2-cpu1), off by default; ALL1 vs B2 at the house: submit prep 30.1 -> 26.3 ms, frame unchanged
  # (card-bound there), picture clean (cap-ALL1). On for the CPU-limited moments (city). Back: drop these five.
  $set.LEOX_SCOPED_CLAMP_UAV = '1'; $set.LEOX_SCOPED_PRELUDE_UAV = '1'; $set.LEOX_LAND_CAPTURE = '1'
  $set.LEOX_PRESENT_QUEUE = '1'; $set.LEOX_PRESENT_ASIDE = '1'
  $set.LEOX_LAZY_COMPARE_MB = '64'; $set.LEOX_LAZY_NARROW = '1'; $set.LEOX_UAV_FOLD = '1'
  $set.LEOX_WAIT_SHARE = '1'; $set.LEOX_TABLE_SAME = '1'; $set.LEOX_MAP_ONCE = '1'; $set.LEOX_NAN_SCRUB = '1'
  # Presents may tear: no DWM frame of latency (user OK'd with the batch; tear lines without G-Sync/FreeSync).
  if (-not $FrameGen) { $set.LEOX_TEARING = '1' }
  $set.LEOX_COPY_ALL_WIDE = '1'
  $set.LEOX_DYNAMIC_SLOTS = '393216'
  $set.LEOX_CARD_HASH_TABLE = '1'; $set.LEOX_CARD_COMPARE_TABLE = '1'
  # 1 GB of windows at the default 80% room (VW1: -4.5 ms). 2048/92 (VW2) starved textures in play: 7,655 of
  # 7,219 MB in use, 175 'no room, new textures wait' (user's session 2026-11-29 14:12, textures missing).
  $set.LEOX_CARD_WINDOWS_MB = '1024'
  # Render-target reserve sized for our Series S targets (~1.07 GB): the default 3,072 MB is released only at
  # 1,536 MB of targets (1440p-tuned), so 2 GB stayed reserved forever and textures waited every frame
  # (SA0: 38 'no room' lines; VR1 with 1280: 9, reserve 0, same speed at 5-6k draws).
  $set.LEOX_CARD_ROOM_FOR_TARGETS_MB = '1280'
  # The water's tiled light runs (every shader stays; VI-BR's dark-block fix c7e228bd5 is in the tree).
  $set.LEOX_WATER_LIGHT = '1'
  # Waits after nothing that writes left out (101Leafy 7d657072ec; QW1: ~300 of ~1,200 a frame, -1..-2.6 ms, picture same).
  $set.LEOX_QUIET_WAITS = '1'
  # Cache in Tools (2026-11-30): a cache in AppData can't always be pre-built
  # before a run; Tools is shared, so `-PreloadOnly` can fill it ahead of a start. Back: cache-combo.
  $set.LEOX_CACHE_DIR = "$Root\leox-cache\combo"
  $set.LEOX_WAVE_WIDE_ONLY = (Get-Content "$Root\test\wave-wide-list.txt" -Raw).Trim()
  $set.LEOX_M2_SKIP_NC_COMPARE = '1'; $set.LEOX_WIDE_SPIN = '200'
  # The game's own LOD and cull settings (Hydra Stage 14 engine.rs; stock here is LOD 1.0, cull 1.0). EK1/EK2:
  # ~-7..-16 ms; with DLSS Performance, 1024 shadows and low volumetrics, ~80.8 -> ~60 ms mean (no extra shaders left out).
  $set.LEOX_LOD_SCALE = '0.35'; $set.LEOX_SMALL_CULL = '2.0'; $set.LEOX_VEHICLE_LOD_BIAS = '0.5'  # Hydra 'OPT' (0.15/4.5 dropped distant objects)
  $set.LEOX_LOW_SHADOWS = '1024'; $set.LEOX_LOW_VOLUMETRIC = '1'
  if ($Dlss -eq 'quality') { $set.LEOX_DLSS_MODE = 'performance' }
  if ($MaxStep) { $set.LEOX_MAX_STEP_MS = $MaxStep }
  # Small fills the title rewrote don't wait for every flight (FT1/FT2: relay waits 5-19 -> 0.2-3 ms a frame,
  # p90 frame up to ~20 ms better; picture same).
  $set.LEOX_FILL_TITLE = '1'
  # The title's own page mappings kept in our books until touched (LT2: its mapping calls 11.2 -> 1.6 ms a frame,
  # ~-2 ms in the normal view, picture same; nothing removed).
  $set.LEOX_SOFT_VIEWS = '1'
  # Guarded textures' safety hash every 64th frame, not 8th (TH1: texture refreshes 14.5 -> ~3 ms, prep -4..-5 ms,
  # p90 -7 ms; 0.0 changes the guard missed, picture same).
  $set.LEOX_TEXTURE_HASH_RARE = '1'
  # The title's write faults open guarded blocks without the guards' lock (GU2: its fault waits 29-36 -> ~1-6 ms a
  # frame; frame time unchanged, but the title's threads stall less; picture same, cap-GU2 frame-10511/11111).
  $set.LEOX_FAULT_UNLOCKED = '1'
}
# A log file of every session (the save problem: what played sessions do that the test runs do not).
$set.LEOX_LOG_FILE = "$env:LOCALAPPDATA\leox\logs\nv-$(Get-Date -Format 'yyyyMMdd-HHmmss').log"
if ($Exe) { $exe = $Exe }
foreach ($kv in ($Extra -split ';' | Where-Object { $_ -match '=' })) { $k, $v = $kv -split '=', 2; $set[$k.Trim()] = $v }
foreach ($k in $set.Keys) { Set-Item -Path "Env:$k" -Value $set[$k] }
"Log: $($set.LEOX_LOG_FILE)  (working folder: $(Get-Location))"
# -PreloadOnly: with these exact settings, translate every shader and make every pipeline the title has made before
# (its book in the cache) into the cache, then stop; the next start begins warm.
if ($PreloadOnly) { & $exe preload "$GameDir"; return }
& $exe run "$GameDir\game_scarlett_master.exe" --execute --console $console
