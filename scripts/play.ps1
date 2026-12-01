# Starts the title with the settings this fork is played with (README.md, "How to run it").
#   scripts\play.ps1 -Exe <path of your own copy's executable>
# -Safe         without the newer, faster ways (the first thing to try when something is wrong)
# -RayTracing   the title's own ray-traced indirect light: lit interiors, about a third slower
# -Build        target\diag (the default, the build all measurements are of) or target\release
# -More         other settings: -More @{BLACKBEBE_PANEL='1'}
# Run it from a normal window, not as administrator: the driver then keeps its shader cache elsewhere.
param(
    [Parameter(Mandatory)][string]$Exe,
    [switch]$Safe,
    [switch]$RayTracing,
    [ValidateSet('diag', 'release')][string]$Build = 'diag',
    [hashtable]$More = @{}
)
$settings = @{
    BLACKBEBE_TEXTURE_NO_WAIT = '1'; BLACKBEBE_RELAY = '2'; BLACKBEBE_WIDE_BACK = '1'; BLACKBEBE_CARD_REHASH_RUNS = '1'
    BLACKBEBE_JOIN_COPIES = '1'; BLACKBEBE_INDIRECT_WINDOW = '1'; BLACKBEBE_RELAY_COPY = '1'; BLACKBEBE_CARD_STEPS = '2'
    BLACKBEBE_INDIRECT_BATCH = '2'; BLACKBEBE_MAP_THREADS = '1'; BLACKBEBE_TITLE_PRIORITIES = '0'; BLACKBEBE_CARD_AWAKE = '1'
    BLACKBEBE_SHOW_AFTER = '1'; BLACKBEBE_AMBIENT = '0.8'; BLACKBEBE_D3D12_DRED = 'light'; BLACKBEBE_SKIP_PIPELINES = 'none'
}
if ($Safe) {
    $settings.BLACKBEBE_UNDER_WIDE = '0'; $settings.BLACKBEBE_LAND_ECHO = '0'
} else {
    $settings.BLACKBEBE_THIN = '1'; $settings.BLACKBEBE_JOIN_PARTS = '8'; $settings.BLACKBEBE_UPLOAD_AHEAD = '1'
}
if ($RayTracing) { $settings.BLACKBEBE_BVH_BUILDER = '1' }
foreach ($k in $More.Keys) { $settings[$k] = $More[$k] }

$blackbebe = Join-Path $PSScriptRoot "..\target\$Build\blackbebe.exe"
if (-not (Test-Path $blackbebe)) { Write-Host "No $blackbebe. Build it first (README.md)."; return }
if (-not (Test-Path $Exe)) { Write-Host "No $Exe."; return }
# (Other settings left over in this window go; where your files are stays.)
$paths = 'BLACKBEBE_CONFIG', 'BLACKBEBE_GAME_DIR', 'BLACKBEBE_CACHE_DIR', 'BLACKBEBE_DATA_DIR'
Get-ChildItem Env:BLACKBEBE_* | Where-Object { $_.Name -notin $paths } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
foreach ($k in $settings.Keys) { Set-Item "Env:$k" $settings[$k] }
$Exe = (Resolve-Path $Exe).Path
Push-Location (Join-Path $PSScriptRoot '..')   # blackbebe.toml is looked for here
try { & $blackbebe run $Exe --execute } finally { Pop-Location }
