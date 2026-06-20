# Build / verify helper for the Wokwi extension.
#
# Compiles the sketch with arduino-cli and stages the artifacts where the
# Wokwi VSCode extension will pick them up:
#
#   build/sketch.ino.elf  <- simbolos de debug + binario cargable
#   build/sketch.ino.bin  <- binario plano (fallback)
#
# Uso (PowerShell):
#   .\build.ps1            # compila y deja artefactos en .\build\
#   .\build.ps1 -Clean     # limpia staging + build/ y recompila
#   .\build.ps1 -Check     # solo valida que arduino-cli + core + libs estan OK

[CmdletBinding()]
param(
    [switch]$Clean,
    [switch]$Check
)

$ErrorActionPreference = 'Stop'

$ScriptDir     = Split-Path -Parent $MyInvocation.MyCommand.Path
$SketchDir     = $ScriptDir
$SketchName    = 'wokwi_simulacion'
$SketchSrc     = Join-Path $ScriptDir 'sketch.ino'
# arduino-cli exige que el .ino se llame igual que su carpeta padre.
$StagingDir    = Join-Path $env:TEMP $SketchName
$BuildOutDir   = Join-Path $env:TEMP 'wokwi-build-out'
$ProjectBuild  = Join-Path $ScriptDir 'build'
$Fqbn          = 'esp32:esp32:esp32doit-devkit-v1'

$env:Path = "$env:Path;$env:LOCALAPPDATA\ArduinoCLI"

function Require-Cmd($name) {
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) {
        Write-Error "$name not found in PATH. Add $env:LOCALAPPDATA\ArduinoCLI to your PATH and reopen the terminal."
    }
}

function Copy-BuildArtifacts {
    if (-not (Test-Path -LiteralPath $BuildOutDir)) {
        Write-Error "No se encontro $BuildOutDir. La compilacion no produjo artefactos."
    }
    if (-not (Test-Path -LiteralPath $ProjectBuild)) {
        New-Item -ItemType Directory -Path $ProjectBuild | Out-Null
    }
    $elfSrc = Join-Path $BuildOutDir "$SketchName.ino.elf"
    $binSrc = Join-Path $BuildOutDir "$SketchName.ino.bin"
    if (Test-Path -LiteralPath $elfSrc) {
        Copy-Item -LiteralPath $elfSrc -Destination (Join-Path $ProjectBuild 'sketch.ino.elf') -Force
    }
    if (Test-Path -LiteralPath $binSrc) {
        Copy-Item -LiteralPath $binSrc -Destination (Join-Path $ProjectBuild 'sketch.ino.bin') -Force
    }
}

if ($Check) {
    Write-Host "=== Checking toolchain ===" -ForegroundColor Cyan
    Require-Cmd arduino-cli
    arduino-cli version
    arduino-cli core list | Select-String 'esp32:esp32'
    arduino-cli lib list | Select-String -Pattern 'DHT sensor|ArduinoJson|LiquidCrystal'
    Write-Host "OK" -ForegroundColor Green
    exit 0
}

Require-Cmd arduino-cli

if ($Clean) {
    foreach ($d in @($StagingDir, $BuildOutDir, $ProjectBuild)) {
        if (Test-Path -LiteralPath $d) {
            Remove-Item -LiteralPath $d -Recurse -Force
        }
    }
}

if (-not (Test-Path -LiteralPath $StagingDir)) {
    New-Item -ItemType Directory -Path $StagingDir | Out-Null
}
$StagedIno = Join-Path $StagingDir "$SketchName.ino"
Copy-Item -LiteralPath $SketchSrc -Destination $StagedIno -Force

# Copiar edge_model/ (headers del TinyML) al staging para que arduino-cli
# resuelva los #include "edge_model/..." relativos al sketch.
$EdgeDir = Join-Path $ScriptDir 'edge_model'
if (Test-Path -LiteralPath $EdgeDir) {
    Copy-Item -LiteralPath $EdgeDir -Destination (Join-Path $StagingDir 'edge_model') -Recurse -Force
}

Write-Host ">>> Compiling $SketchName for $Fqbn ..." -ForegroundColor Cyan
arduino-cli compile --fqbn $Fqbn --build-path $BuildOutDir $StagingDir

if ($LASTEXITCODE -eq 0) {
    Copy-BuildArtifacts
    Write-Host ">>> Build OK. Artefactos en $ProjectBuild" -ForegroundColor Green
    Write-Host ">>> wokwi.toml apunta a build/sketch.ino.elf -- recarga el simulador Wokwi." -ForegroundColor Green
} else {
    Write-Error "Build failed (exit $LASTEXITCODE)"
}
