$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Resolve-Path (Join-Path $ScriptDir "..")

if (-not (Get-Command wasm-pack -ErrorAction SilentlyContinue)) {
    Write-Error "wasm-pack is required. Install via: cargo install wasm-pack"
    exit 1
}

Push-Location $RepoRoot
try {
    Write-Host "[mechcore-3d] Building crates/mechcore-wasm (target=nodejs) -> packages/mechcore-3d/pkg"
    wasm-pack build crates/mechcore-wasm --target nodejs --out-dir ../../packages/mechcore-3d/pkg
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    Write-Host "[mechcore-3d] Building crates/mechcore-wasm (target=web, stateless edge) -> packages/mechcore-3d/pkg-edge"
    wasm-pack build crates/mechcore-wasm --target web --out-dir ../../packages/mechcore-3d/pkg-edge
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    Write-Host "[mechcore-3d] Build complete. Generated files (pkg & pkg-edge):"
    Get-ChildItem (Join-Path $RepoRoot "packages/mechcore-3d/pkg") | Format-Table Name, Length -AutoSize
    Get-ChildItem (Join-Path $RepoRoot "packages/mechcore-3d/pkg-edge") | Format-Table Name, Length -AutoSize
}
finally {
    Pop-Location
}
