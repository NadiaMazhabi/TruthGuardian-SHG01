# Truth Guardian V9 — multi-version Python environment bootstrap.
# Python 3.10–3.14 (64-bit CPython) is supported by this developer launcher.
# Prefer existing 3.10, never alter system PATH, and never change the default Python.
param([Parameter(Mandatory=$true)][string]$ProjectRoot)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

try {
    $root = (Resolve-Path -LiteralPath $ProjectRoot).Path.TrimEnd('\')
    $venvDir = Join-Path $root '.venv'
    $venvPython = Join-Path $venvDir 'Scripts\python.exe'
    $logDir = Join-Path $root 'logs'
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
    $log = Join-Path $logDir 'python_discovery.txt'
    "Truth Guardian Python discovery | $(Get-Date -Format o)" | Set-Content -LiteralPath $log -Encoding UTF8
    $localPython = Join-Path $root 'runtime\Python312\python.exe'

    function Log([string]$message) {
        $message | Add-Content -LiteralPath $log -Encoding UTF8
    }

    function Inspect-Python([string]$executable, [string[]]$prefix = @(), [string]$origin = 'unknown') {
        if ([string]::IsNullOrWhiteSpace($executable)) { return $null }
        try {
            if ($executable -match '[\\/]') {
                if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) { return $null }
            } elseif (-not (Get-Command -Name $executable -ErrorAction SilentlyContinue)) {
                return $null
            }
            # Print machine-readable version, bitness and effective interpreter path.
            $code = 'import sys,struct;print("%s|%s|%s"%(".".join(map(str,sys.version_info[:3])),struct.calcsize("P")*8,sys.executable))'
            $out = & $executable @prefix -c $code 2>$null | Select-Object -Last 1
            if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
            $values = ([string]$out).Trim().Split('|')
            if ($values.Length -ne 3) { return $null }
            $version = [version]$values[0]
            $bits = 0
            if (-not [int]::TryParse($values[1], [ref]$bits)) { return $null }
            if ($version.Major -ne 3 -or $version.Minor -lt 10 -or $version.Minor -gt 14 -or $bits -ne 64) {
                Log "SKIP: $origin : $executable $($prefix -join ' ') -> $version / $bits-bit (requires Python 3.10–3.14 64-bit)"
                return $null
            }
            Log "OK: $origin : $executable $($prefix -join ' ') -> $version / $bits-bit : $($values[2])"
            return [pscustomobject]@{ Executable=$executable; Prefix=@($prefix); Version=$version; Minor=$version.Minor; Bits=$bits; Effective=$values[2]; Origin=$origin }
        } catch {
            Log "ERROR: $origin : $executable -> $($_.Exception.GetType().Name)"
            return $null
        }
    }

    # A healthy, compatible existing environment stays in place.
    $current = Inspect-Python $venvPython @() 'existing .venv'
    if ($null -ne $current) {
        Write-Host "[1/4] Keeping existing Python $($current.Version) virtual environment." -ForegroundColor Green
        exit 0
    }

    # Collect candidate interpreters from a broad set of official discovery routes.
    $candidates = New-Object System.Collections.Generic.List[object]
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)

    function Add-Candidate([string]$exe, [string[]]$prefix = @(), [string]$origin = 'discovered') {
        if ([string]::IsNullOrWhiteSpace($exe)) { return }
        $exe = $exe.Trim().Trim('"')
        $key = $exe + '|' + ($prefix -join ' ')
        if ($seen.Add($key)) {
            $candidates.Add([pscustomobject]@{ Exe=$exe; Args=@($prefix); Origin=$origin })
        }
    }

    Add-Candidate $localPython @() 'local project runtime'
    # These are especially important for machines with multiple Python installations.
    foreach ($minor in @(10,11,12,13,14)) {
        Add-Candidate 'py' @("-3.$minor") 'Python launcher'
    }
    Add-Candidate 'python' @() 'default PATH interpreter'
    Add-Candidate 'python3' @() 'PATH interpreter'
    foreach ($minor in @(10,11,12,13,14)) { Add-Candidate "python3.$minor" @() 'PATH interpreter' }

    foreach ($prefixPath in @($env:VIRTUAL_ENV, $env:CONDA_PREFIX)) {
        if ($prefixPath) { Add-Candidate (Join-Path $prefixPath 'Scripts\python.exe') @() 'active virtual/conda environment' }
    }

    foreach ($command in @(Get-Command python,python3,py -All -ErrorAction SilentlyContinue)) {
        if ($command -and $command.Source -and $command.Source -like '*python*.exe') {
            Add-Candidate $command.Source @() 'Get-Command'
        }
    }

    foreach ($cmd in @('python','python3')) {
        try {
            foreach ($item in @(& where.exe $cmd 2>$null)) {
                if ($item -and $item.Trim().ToLowerInvariant().EndsWith('.exe')) {
                    Add-Candidate $item @() 'where.exe'
                }
            }
        } catch { }
    }

    # The launcher can enumerate Python paths even if 'python' currently points to 3.14.
    try {
        $pyList = @(& py -0p 2>$null)
        foreach ($line in $pyList) {
            if ($line -match '([A-Za-z]:\\[^\r\n]*?python(?:w)?\.exe)') {
                Add-Candidate $Matches[1] @() 'py -0p'
            }
        }
    } catch { }

    # PEP 514 registry entries, per-user and system-wide; 32-bit registry view too.
    foreach ($registry in @('HKCU:\Software\Python','HKLM:\Software\Python', 'HKLM:\Software\WOW6432Node\Python')) {
        if (-not (Test-Path $registry)) { continue }
        try {
            foreach ($vendor in @(Get-ChildItem -LiteralPath $registry -ErrorAction SilentlyContinue)) {
                foreach ($versionKey in @(Get-ChildItem -LiteralPath $vendor.PSPath -ErrorAction SilentlyContinue)) {
                    $installKey = Join-Path $versionKey.PSPath 'InstallPath'
                    if (-not (Test-Path $installKey)) { continue }
                    $install = Get-Item -LiteralPath $installKey -ErrorAction SilentlyContinue
                    if (-not $install) { continue }
                    $explicit = $install.GetValue('ExecutablePath', '')
                    if ($explicit) { Add-Candidate $explicit @() 'PEP514 registry' }
                    $folder = $install.GetValue('', '')
                    if ($folder) { Add-Candidate (Join-Path $folder 'python.exe') @() 'PEP514 registry' }
                }
            }
        } catch { Log "Registry scan failed for: $registry" }
    }

    $standardParents = New-Object System.Collections.Generic.List[string]
    if ($env:LOCALAPPDATA) { $standardParents.Add((Join-Path $env:LOCALAPPDATA 'Programs\Python')) }
    if ($env:ProgramFiles) { $standardParents.Add($env:ProgramFiles) }
    $programFilesX86 = [Environment]::GetEnvironmentVariable('ProgramFiles(x86)')
    if ($programFilesX86) { $standardParents.Add($programFilesX86) }
    $standardParents.Add('C:\')
    foreach ($minor in @(10,11,12,13,14)) {
        $suffix = "3$minor" # Python310, Python314, etc.
        foreach ($parent in $standardParents) {
            Add-Candidate (Join-Path $parent "Python$suffix\python.exe") @() 'standard install path'
        }
    }

    $found = New-Object System.Collections.Generic.List[object]
    foreach ($candidate in $candidates) {
        $result = Inspect-Python $candidate.Exe $candidate.Args $candidate.Origin
        if ($result) { $found.Add($result) }
    }
    # Prefer 3.10.11 if present; otherwise 3.11–3.14 in order. Ties favor local.
    $chosen = $found | Sort-Object -Property @{Expression='Minor';Ascending=$true},@{Expression={ if ($_.Origin -eq 'local project runtime') { 0 } else { 1 } };Ascending=$true} | Select-Object -First 1

    if (-not $chosen) {
        Write-Host '[1/4] No compatible Python was located automatically.' -ForegroundColor Yellow
        Write-Host "Discovery report: $log"
        Write-Host 'If Python 3.10 is installed in a custom location, paste its python.exe path.'
        $custom = Read-Host 'Full python.exe path (press Enter to continue to optional local setup)'
        if ($custom) { $chosen = Inspect-Python $custom @() 'manual path' }
    }

    if (-not $chosen) {
        Write-Host '[1/4] Python 3.10–3.14, 64-bit not found or incompatible.' -ForegroundColor Yellow
        $reply = Read-Host 'Install official Python 3.12.10 into this project only? [y/N]'
        if ($reply.Trim().ToLowerInvariant() -notin @('y','yes')) {
            throw "No Python was selected. See logs\python_discovery.txt before installing anything."
        }
        if (-not [Environment]::Is64BitOperatingSystem) { throw 'A 64-bit Windows system is required.' }
        $runtimeDir = Join-Path $root 'runtime'
        $targetDir = Join-Path $runtimeDir 'Python312'
        New-Item -ItemType Directory -Path $runtimeDir -Force | Out-Null
        $installer = Join-Path $runtimeDir 'python-3.12.10-amd64.exe'
        $downloadUrl = 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe'
        if (-not (Test-Path -LiteralPath $installer -PathType Leaf)) {
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -Uri $downloadUrl -OutFile $installer -UseBasicParsing -TimeoutSec 150
        }
        $signature = Get-AuthenticodeSignature -FilePath $installer
        $publisher = if ($signature.SignerCertificate) { $signature.SignerCertificate.Subject } else { '' }
        if ($signature.Status -ne 'Valid' -or $publisher -notmatch 'Python Software Foundation') {
            Remove-Item -LiteralPath $installer -ErrorAction SilentlyContinue
            throw 'Python installer publisher signature could not be verified.'
        }
        New-Item -ItemType Directory -Path $targetDir -Force | Out-Null
        $setupArgs = @('/quiet','InstallAllUsers=0','Include_launcher=0','AssociateFiles=0','PrependPath=0','Include_pip=1','Include_test=0',('TargetDir="'+$targetDir+'"'))
        $setup = Start-Process -FilePath $installer -ArgumentList ($setupArgs -join ' ') -PassThru -Wait
        if ($setup.ExitCode -notin @(0,3010)) { throw "Local Python setup exited $($setup.ExitCode)." }
        $chosen = Inspect-Python (Join-Path $targetDir 'python.exe') @() 'new local runtime'
        if (-not $chosen) { throw 'Local Python installation was not usable.' }
    }

    Write-Host "[1/4] Selected Python $($chosen.Version) ($($chosen.Origin))" -ForegroundColor Green
    Write-Host "      $($chosen.Effective)"
    Log "SELECTED: $($chosen.Effective) — $($chosen.Version)"

    if (Test-Path -LiteralPath $venvDir) {
        $old = Join-Path $root ('.venv.backup_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
        Move-Item -LiteralPath $venvDir -Destination $old
        Write-Host "Previous incompatible .venv preserved: $old" -ForegroundColor Yellow
    }
    $runArgs = @($chosen.Prefix)
    & $chosen.Executable @runArgs -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw 'Unable to create venv; verify that this Python has venv/pip.' }
    $final = Inspect-Python $venvPython @() 'new .venv'
    if (-not $final) { throw 'New virtual environment could not start.' }
    Write-Host "[1/4] Ready: isolated virtual environment (Python $($final.Version))." -ForegroundColor Green
    exit 0
} catch {
    Write-Host ('ERROR: ' + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
