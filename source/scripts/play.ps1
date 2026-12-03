# Starts the title with the settings this fork is played with (README.md, "How to run it").
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
# -Build        target\diag (the default, the build all measurements are of) or target\release
# -More         other settings: -More @{LEOX_PANEL='1'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [hashtable]$More = @{}
)
$settings = @{
    LEOX_TEXTURE_NO_WAIT = '1'; LEOX_RELAY = '2'; LEOX_WIDE_BACK = '1'; LEOX_CARD_REHASH_RUNS = '1'
    LEOX_JOIN_COPIES = '1'; LEOX_INDIRECT_WINDOW = '1'; LEOX_RELAY_COPY = '1'; LEOX_CARD_STEPS = '2'
    LEOX_INDIRECT_BATCH = '2'; LEOX_MAP_THREADS = '1'; LEOX_TITLE_PRIORITIES = '0'; LEOX_CARD_AWAKE = '1'
    LEOX_SHOW_AFTER = '1'; LEOX_AMBIENT = '0.8'; LEOX_D3D12_DRED = 'light'; LEOX_SKIP_PIPELINES = 'none'
}
if ($Safe) {
    $settings.LEOX_UNDER_WIDE = '0'; $settings.LEOX_LAND_ECHO = '0'
} else {
    $settings.LEOX_THIN = '1'; $settings.LEOX_JOIN_PARTS = '8'; $settings.LEOX_UPLOAD_AHEAD = '1'
}
if ($RayTracing) { $settings.LEOX_BVH_BUILDER = '1' }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$leox = Join-Path $PSScriptRoot "..\target\$Build\leox.exe"
if (-not (Test-Path $leox)) { Write-Host "No $leox. Build it first (README.md)."; return }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; return }
# (Other settings left over in this window go; where your files are stays.)
$paths = 'LEOX_CONFIG', 'LEOX_GAME_DIR', 'LEOX_CACHE_DIR', 'LEOX_DATA_DIR'
Get-ChildItem Env:LEOX_* | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
$Exe = (Resolve-Path $Exe).Path
Push-Location (Join-Path $PSScriptRoot '..')   # leox.toml is looked for here
try { & $leox run $Exe --execute } finally { Pop-Location }
