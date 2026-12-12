<#
.SYNOPSIS
    WinRM, CIM/DCOM & SMB Remote Management & Migration Tool for Remote GPU OCR Training Workstation
    Configure target via -ComputerName / -FallbackIP or env vars PADDLEOCR_REMOTE_HOST / PADDLEOCR_REMOTE_IP

.DESCRIPTION
    Manages the full lifecycle of the PADDLEOCRTRAIN project on a remote GPU workstation
    over Windows Remote Management (WinRM Kerberos/NTLM, with automatic CIM-DCOM + SMB fallback when
    DNS caches stale IPs or non-elevated shells lack TrustedHosts):
      - ping            : Test SMB & WinRM/CIM connectivity, remote workspace directory, Python 3.10, and GPU status.
      - init-env        : Clean stale/copied .venv (from another drive/host) and rebuild a clean .venv at $RemotePath.
      - verify          : Run scripts\verify_env.py and nvidia-smi on the remote machine.
      - sync-push       : Incrementally push code, configs, data, weights, and packages\ to remote (strictly excluding .venv & archives).
      - sync-pull       : Incrementally pull trained checkpoints, logs, and OpenVINO IR models from remote output\ to local.
      - start-train-rec : Launch detached background PP-OCRv6 recognition training (8g/v2 profile) on remote GPU.
      - start-train-det : Launch detached background DB text detection training (v2/finetune profile) on remote GPU.
      - status          : Check active remote training process status, GPU VRAM/utilization, and recent log tail.
      - logs            : View the latest remote training log output.
      - stop-train      : Terminate active remote training process tree and release GPU VRAM.
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("ping", "verify", "init-env", "sync-push", "sync-pull", "start-train-rec", "start-train-det", "status", "logs", "stop-train")]
    [string]$Action = "status",

    [Parameter()]
    [string]$ComputerName = $env:PADDLEOCR_REMOTE_HOST,

    [Parameter()]
    [string]$FallbackIP = $env:PADDLEOCR_REMOTE_IP,

    [Parameter()]
    [switch]$UseIP,

    [Parameter()]
    [System.Management.Automation.PSCredential]$Credential = $null,

    [Parameter()]
    [string]$RemotePath = $(if ($env:PADDLEOCR_REMOTE_PATH) { $env:PADDLEOCR_REMOTE_PATH } else { "D:\projects\PADDLEOCRTRAIN" }),

    [Parameter()]
    [string]$LocalPath = "",

    [Parameter()]
    [ValidateSet("8g", "5g", "cpu", "finetune", "tiny", "v2")]
    [string]$Profile = "8g",

    [Parameter()]
    [string]$ExtraArgs = "",

    [Parameter()]
    [int]$TailLines = 50,

    [Parameter()]
    [switch]$Offline,

    [Parameter()]
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($ComputerName)) {
    $ComputerName = "gpu-workstation.example.com"
}
if ([string]::IsNullOrWhiteSpace($FallbackIP)) {
    $FallbackIP = "192.0.2.100"
}

if ([string]::IsNullOrWhiteSpace($LocalPath)) {
    $LocalPath = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}

$TargetHost = if ($UseIP) { $FallbackIP } else { $ComputerName }

function Get-SmbUncPath([string]$HostOrIp, [string]$WinPath) {
    $sharePath = $WinPath -replace '^([A-Za-z]):', '$1$'
    return "\\$HostOrIp\$sharePath"
}

function Resolve-AccessibleSmbPath {
    foreach ($candidate in @($FallbackIP, $ComputerName)) {
        $unc = Get-SmbUncPath -HostOrIp $candidate -WinPath $RemotePath
        $uncRoot = Split-Path -Parent $unc
        if (Test-Path $uncRoot -ErrorAction SilentlyContinue) {
            return $unc
        }
    }
    return $null
}

function Write-Header([string]$Title) {
    Write-Host "======================================================================" -ForegroundColor Cyan
    Write-Host "[Remote-4060] $Title" -ForegroundColor Cyan
    Write-Host "  Local  : $LocalPath" -ForegroundColor DarkGray
    Write-Host "  Remote : \\$FallbackIP\$($RemotePath -replace ':', '$') ($ComputerName)" -ForegroundColor DarkGray
    Write-Host "======================================================================" -ForegroundColor Cyan
}

function Try-NewWinRmSession {
    $candidates = if ($UseIP) { @($FallbackIP) } else { @($ComputerName, $FallbackIP) }
    foreach ($hostTarget in $candidates) {
        # Skip hostname if DNS resolves to a different (stale) IP than FallbackIP
        if ($hostTarget -eq $ComputerName -and -not $UseIP) {
            try {
                $dnsIps = @(Resolve-DnsName $ComputerName -ErrorAction Stop | Where-Object { $_.IPAddress } | ForEach-Object { $_.IPAddress })
                if ($dnsIps.Count -gt 0 -and ($dnsIps -notcontains $FallbackIP)) {
                    Write-Host "[Info] DNS for '$ComputerName' still points to stale IP ($($dnsIps -join ', ')) instead of $FallbackIP; routing directly to $FallbackIP..." -ForegroundColor DarkYellow
                    continue
                }
            } catch {}
        }
        $sessionParams = @{
            ComputerName = $hostTarget
            ErrorAction  = "Stop"
        }
        if ($null -ne $Credential) {
            $sessionParams["Credential"] = $Credential
        }
        try {
            return (New-PSSession @sessionParams)
        } catch {
            continue
        }
    }
    return $null
}

function New-RemoteCimSession {
    $opt = New-CimSessionOption -Protocol Dcom
    $cimParams = @{
        ComputerName  = $FallbackIP
        SessionOption = $opt
        ErrorAction   = "Stop"
    }
    if ($null -ne $Credential) {
        $cimParams["Credential"] = $Credential
    }
    return (New-CimSession @cimParams)
}

function Invoke-RemoteSyncCmdViaCim([Microsoft.Management.Infrastructure.CimSession]$Cim, [string]$SmbRoot, [string]$CmdBody, [int]$TimeoutSec = 180) {
    $logDirSmb = Join-Path $SmbRoot "output\logs"
    if (-not (Test-Path $logDirSmb)) {
        New-Item -ItemType Directory -Force -Path $logDirSmb | Out-Null
    }
    $stamp = [Guid]::NewGuid().ToString("N").Substring(0, 8)
    $outRel = "output\logs\_cim_cmd_${stamp}.log"
    $rcRel  = "output\logs\_cim_cmd_${stamp}.rc"
    $outWin = Join-Path $RemotePath $outRel
    $rcWin  = Join-Path $RemotePath $rcRel
    $outSmb = Join-Path $SmbRoot $outRel
    $rcSmb  = Join-Path $SmbRoot $rcRel

    $wrappedCmd = "cmd.exe /c `"cd /d `"$RemotePath`" && ($CmdBody) > `"$outWin`" 2>&1 & call echo %ERRORLEVEL% > `"$rcWin`"`""
    $res = Invoke-CimMethod -CimSession $Cim -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine      = $wrappedCmd
        CurrentDirectory = $RemotePath
    }
    if ($res.ReturnValue -ne 0) {
        throw "Remote Win32_Process.Create failed with return value $($res.ReturnValue)"
    }
    $procId = [int]$res.ProcessId
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        $p = Get-CimInstance -CimSession $Cim -ClassName Win32_Process -Filter "ProcessId = $procId" -ErrorAction SilentlyContinue
        if ($null -eq $p -and (Test-Path $rcSmb)) {
            break
        }
        Start-Sleep -Milliseconds 600
    }
    Start-Sleep -Milliseconds 250
    $textOut = if (Test-Path $outSmb) { Get-Content $outSmb -Raw -Encoding UTF8 -ErrorAction SilentlyContinue } else { "" }
    $exitCode = 0
    if (Test-Path $rcSmb) {
        $rawRc = (Get-Content $rcSmb -Raw).Trim()
        [void][int]::TryParse($rawRc, [ref]$exitCode)
    }
    Remove-Item -Force -ErrorAction SilentlyContinue $outSmb, $rcSmb
    return [PSCustomObject]@{
        ExitCode = $exitCode
        Output   = $textOut
    }
}

function Invoke-SyncPush {
    Write-Header "Incremental Sync PUSH (Local -> Remote $FallbackIP, excluding .venv & archives)"
    $includeDirs = @("configs", "scripts", "tools", "ppocr", "data", "exampledata", "weights", "packages", "openspec", "docs")
    $includeFiles = @("requirements.txt", "run_train_rec.bat", "run_train_det.bat", "README.md", ".gitignore")

    if ($DryRun) {
        Write-Host "[Dry-Run] Would sync directories: $($includeDirs -join ', ')" -ForegroundColor Green
        Write-Host "[Dry-Run] Would sync root files : $($includeFiles -join ', ')" -ForegroundColor Green
        Write-Host "[Dry-Run] Strictly excluded     : .venv, __pycache__, .git, *.rar, *.zip, output, scratch" -ForegroundColor Yellow
        return
    }

    $smbDest = Resolve-AccessibleSmbPath
    if ($null -ne $smbDest) {
        Write-Host "[Transport] Using direct high-speed SMB share: $smbDest" -ForegroundColor Cyan
        if (-not (Test-Path $smbDest)) {
            New-Item -ItemType Directory -Force -Path $smbDest | Out-Null
        }

        foreach ($file in $includeFiles) {
            $localFile = Join-Path $LocalPath $file
            if (Test-Path $localFile) {
                $remoteFile = Join-Path $smbDest $file
                Copy-Item -Path $localFile -Destination $remoteFile -Force
                Write-Host "  [Sync File] $file"
            }
        }

        $legacyExcludes = @(
            (Join-Path $LocalPath "data\images"),
            (Join-Path $LocalPath "data\processed"),
            (Join-Path $LocalPath "data\dataset_3000"),
            (Join-Path $LocalPath "exampledata\synth_images"),
            (Join-Path $LocalPath "exampledata\dataset"),
            (Join-Path $LocalPath "exampledata\dataset_backup_orig30")
        )
        $xdQuoted = ($legacyExcludes | ForEach-Object { "`"$_`"" }) -join " "

        foreach ($dir in $includeDirs) {
            $localDir = Join-Path $LocalPath $dir
            if (-not (Test-Path $localDir)) { continue }
            $remoteDir = Join-Path $smbDest $dir
            cmd.exe /c "robocopy `"$localDir`" `"$remoteDir`" /E /XO /FFT /R:2 /W:1 /MT:16 /XD .venv __pycache__ .git $xdQuoted /XF *.pyc *.rar *.zip /NFL /NDL /NJH /NJS >nul"
            if ($LASTEXITCODE -ge 8) {
                throw "robocopy failed for directory '$dir' with exit code $LASTEXITCODE"
            }
            Write-Host "  [Sync Dir ] $($dir.PadRight(12)) -> Synchronized (robocopy /MT:16)" -ForegroundColor Green
        }

        $ds3000Local = Join-Path $LocalPath "data\dataset_3000"
        if (Test-Path $ds3000Local) {
            $ds3000Remote = Join-Path $smbDest "data\dataset_3000"
            cmd.exe /c "robocopy `"$ds3000Local`" `"$ds3000Remote`" /MIR /FFT /R:2 /W:1 /MT:16 /XF *.pyc *.rar *.zip /NFL /NDL /NJH /NJS >nul"
            if ($LASTEXITCODE -ge 8) {
                throw "robocopy /MIR failed for 'data\dataset_3000' with exit code $LASTEXITCODE"
            }
            Write-Host "  [Mirror   ] data\dataset_3000 -> Cleanly mirrored 3,000-image dataset (robocopy /MIR /MT:16)" -ForegroundColor Green
        }

        Write-Host "[OK] Incremental Sync PUSH complete via SMB (.venv & archives strictly excluded)." -ForegroundColor Green
        return
    }

    $session = Try-NewWinRmSession
    if ($null -eq $session) {
        throw "Neither SMB share (\\$FallbackIP\D$) nor WinRM PSSession to $FallbackIP is reachable. If needed, run in Admin PowerShell: Start-Service WinRM; Set-Item WSMan:\localhost\Client\TrustedHosts -Value '$FallbackIP,$ComputerName' -Force"
    }
    try {
        Invoke-Command -Session $session -ScriptBlock {
            param($rPath)
            if (-not (Test-Path $rPath)) { New-Item -ItemType Directory -Force -Path $rPath | Out-Null }
        } -ArgumentList $RemotePath

        foreach ($file in $includeFiles) {
            $localFile = Join-Path $LocalPath $file
            if (Test-Path $localFile) {
                Copy-Item -Path $localFile -Destination (Join-Path $RemotePath $file) -ToSession $session -Force
            }
        }
        foreach ($dir in $includeDirs) {
            $localDir = Join-Path $LocalPath $dir
            if (-not (Test-Path $localDir)) { continue }
            $files = Get-ChildItem -Path $localDir -Recurse -File | Where-Object {
                $_.FullName -notmatch "\\__pycache__\\" -and $_.Extension -notin @(".pyc", ".rar", ".zip") -and $_.FullName -notmatch "\\\.venv\\" -and $_.FullName -notmatch "\\data\\(images|processed)\\" -and $_.FullName -notmatch "\\exampledata\\(synth_images|dataset|dataset_backup_orig30)\\"
            }
            foreach ($f in $files) {
                $relPath = $f.FullName.Substring($LocalPath.Length).TrimStart('\')
                $destFile = Join-Path $RemotePath $relPath
                $destParent = Split-Path -Parent $destFile
                Invoke-Command -Session $session -ScriptBlock { param($dp) if (-not (Test-Path $dp)) { New-Item -ItemType Directory -Force -Path $dp | Out-Null } } -ArgumentList $destParent
                Copy-Item -Path $f.FullName -Destination $destFile -ToSession $session -Force
            }
        }
    } finally {
        if ($null -ne $session) { Remove-PSSession $session }
    }
}

function Invoke-SyncPull {
    Write-Header "Incremental Sync PULL (Remote output\ -> Local output\)"
    if ($DryRun) {
        Write-Host "[Dry-Run] Would pull updated files from $RemotePath\output to $LocalPath\output" -ForegroundColor Green
        return
    }

    $smbDest = Resolve-AccessibleSmbPath
    if ($null -ne $smbDest) {
        $remoteOutDir = Join-Path $smbDest "output"
        if (-not (Test-Path $remoteOutDir)) {
            Write-Host "[INFO] No output\ directory found at $remoteOutDir." -ForegroundColor Yellow
            return
        }
        $localOutDir = Join-Path $LocalPath "output"
        if (-not (Test-Path $localOutDir)) {
            New-Item -ItemType Directory -Force -Path $localOutDir | Out-Null
        }
        cmd.exe /c "robocopy `"$remoteOutDir`" `"$localOutDir`" /E /XO /FFT /R:2 /W:1 /MT:16 /XD *_211bak rec_ppocrv6_5g rec_finetune_8g rec_finetune_tiny det_finetune det_finetune_tiny det_ppocrv6 /NFL /NDL /NJH /NJS >nul"
        if ($LASTEXITCODE -ge 8) {
            throw "robocopy pull failed with exit code $LASTEXITCODE"
        }
        Write-Host "[OK] Incremental Sync PULL complete via SMB (robocopy /MT:16) into $localOutDir." -ForegroundColor Green
        return
    }

    $session = Try-NewWinRmSession
    if ($null -eq $session) { throw "Cannot connect to $FallbackIP via SMB or WinRM." }
    try {
        $remoteFiles = Invoke-Command -Session $session -ScriptBlock {
            param($rBase)
            $outDir = Join-Path $rBase "output"
            if (-not (Test-Path $outDir)) { return @() }
            Get-ChildItem -Path $outDir -Recurse -File | ForEach-Object {
                [PSCustomObject]@{ FullName = $_.FullName; RelPath = $_.FullName.Substring($rBase.Length).TrimStart('\'); Length = $_.Length; LastWriteUtc = $_.LastWriteTimeUtc.Ticks }
            }
        } -ArgumentList $RemotePath
        foreach ($rf in $remoteFiles) {
            $localDest = Join-Path $LocalPath $rf.RelPath
            $localParent = Split-Path -Parent $localDest
            if (-not (Test-Path $localParent)) { New-Item -ItemType Directory -Force -Path $localParent | Out-Null }
            Copy-Item -Path $rf.FullName -Destination $localDest -FromSession $session -Force
        }
    } finally {
        if ($null -ne $session) { Remove-PSSession $session }
    }
}

switch ($Action) {
    "ping" {
        Write-Header "Probing Remote Workstation ($FallbackIP) & GPU Hardware"
        if ($DryRun) {
            Write-Host "[Dry-Run] Would connect to $TargetHost and verify $RemotePath, Python 3.10, and GPU." -ForegroundColor Green
            break
        }
        $smbDest = Resolve-AccessibleSmbPath
        if ($null -ne $smbDest) {
            Write-Host "  [SMB Share]   : Accessible ($smbDest)" -ForegroundColor Green
            if (Test-Path "$smbDest\.venv\Scripts\activate.bat") {
                $venvLine = Get-Content "$smbDest\.venv\Scripts\activate.bat" | Where-Object { $_ -match "^set VIRTUAL_ENV=" }
                Write-Host "  [Remote .venv]: $venvLine" -ForegroundColor Green
            }
        }
        $session = Try-NewWinRmSession
        if ($null -ne $session) {
            try {
                Invoke-Command -Session $session -ScriptBlock {
                    param($rPath)
                    Write-Host "  Hostname      : $env:COMPUTERNAME ($env:USERDOMAIN\$env:USERNAME)"
                    Write-Host "  Workspace Dir : $rPath (Exists: $(Test-Path $rPath))"
                    cmd.exe /c "py -3.10 --version 2>&1 || python --version 2>&1" | ForEach-Object { Write-Host "  Python        : $_" }
                    nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader 2>&1 | ForEach-Object { Write-Host "  NVIDIA GPU    : $_" }
                } -ArgumentList $RemotePath
            } finally {
                Remove-PSSession $session
            }
        } elseif ($null -ne $smbDest) {
            $cim = New-RemoteCimSession
            try {
                $os = Get-CimInstance -CimSession $cim -ClassName Win32_OperatingSystem
                Write-Host "  [CIM/DCOM]    : Connected to $($os.CSName) ($FallbackIP)" -ForegroundColor Green
                $probe = Invoke-RemoteSyncCmdViaCim -Cim $cim -SmbRoot $smbDest -CmdBody "echo PYTHON: && .venv\Scripts\python.exe --version && echo GPU: && nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv,noheader"
                $probe.Output.TrimEnd() -split "`r?`n" | ForEach-Object { Write-Host "  $_" }
            } finally {
                Remove-CimSession $cim
            }
        } else {
            Write-Host "  Start-Service WinRM; Set-Item WSMan:\localhost\Client\TrustedHosts -Value '$FallbackIP,$ComputerName' -Force" -ForegroundColor Yellow
            throw "Remote workstation $FallbackIP unreachable via both WinRM and SMB/CIM."
        }
    }

    "init-env" {
        Write-Header "Initializing & Self-Healing Remote Virtual Environment (.venv)"
        if ($DryRun) { break }
        $smbDest = Resolve-AccessibleSmbPath
        $cim = New-RemoteCimSession
        try {
            $hasOfflineWheels = (Test-Path "$smbDest\packages") -and (@(Get-ChildItem "$smbDest\packages\*.whl" -ErrorAction SilentlyContinue).Count -gt 0)
            $setupCmd = if ($Offline.IsPresent -or $hasOfflineWheels) { "scripts\install_offline.bat --recreate" } else { "scripts\setup_env.bat --recreate" }
            $res = Invoke-RemoteSyncCmdViaCim -Cim $cim -SmbRoot $smbDest -CmdBody $setupCmd -TimeoutSec 900
            Write-Host $res.Output
            if ($res.ExitCode -ne 0) { throw "Remote environment setup exited with code $($res.ExitCode)" }
        } finally {
            Remove-CimSession $cim
        }
    }

    "verify" {
        Write-Header "Verifying Remote Environment & RTX 4060 Acceleration"
        if ($DryRun) { break }
        $smbDest = Resolve-AccessibleSmbPath
        $session = Try-NewWinRmSession
        if ($null -ne $session) {
            try {
                Invoke-Command -Session $session -ScriptBlock {
                    param($rPath)
                    Set-Location $rPath
                    cmd.exe /c "`".venv\Scripts\python.exe`" scripts\verify_env.py 2>&1"
                    if ($LASTEXITCODE -ne 0) { throw "Environment verification failed with exit code $LASTEXITCODE" }
                } -ArgumentList $RemotePath
            } finally {
                Remove-PSSession $session
            }
        } else {
            $cim = New-RemoteCimSession
            try {
                $res = Invoke-RemoteSyncCmdViaCim -Cim $cim -SmbRoot $smbDest -CmdBody "set PYTHONIOENCODING=utf-8&& `".venv\Scripts\python.exe`" scripts\verify_env.py" -TimeoutSec 120
                Write-Host $res.Output
                if ($res.ExitCode -ne 0) { throw "Environment verification failed with exit code $($res.ExitCode)" }
            } finally {
                Remove-CimSession $cim
            }
        }
    }

    "sync-push" {
        Invoke-SyncPush
    }

    "sync-pull" {
        Invoke-SyncPull
    }

    { $_ -in @("start-train-rec", "start-train-det") } {
        $isRec = ($Action -eq "start-train-rec")
        $detProfArg = if ($Profile -in @("finetune", "v2", "tiny", "cpu")) { $Profile } else { "" }
        $taskName = if ($isRec) { "rec_$Profile" } elseif ($detProfArg) { "det_$detProfArg" } else { "det" }
        $launcherCmd = if ($isRec) {
            "run_train_rec.bat $Profile $ExtraArgs".Trim()
        } else {
            "run_train_det.bat $detProfArg $ExtraArgs".Trim()
        }
        Write-Header "Launching Detached Background Training ($taskName) on Remote RTX 4060"

        if ($DryRun) {
            Write-Host "[Dry-Run] Would spawn detached Win32_Process on $FallbackIP in $RemotePath :" -ForegroundColor Green
            Write-Host "          cmd.exe /c `"$launcherCmd > output\logs\train_${taskName}_<timestamp>.log 2>&1`"" -ForegroundColor Green
            break
        }

        $smbDest = Resolve-AccessibleSmbPath
        $cim = New-RemoteCimSession
        try {
            if (-not (Test-Path "$smbDest\.venv\Scripts\python.exe")) {
                throw "Remote .venv not found at $RemotePath. Run '-Action init-env' first."
            }
            $logDirSmb = Join-Path $smbDest "output\logs"
            if (-not (Test-Path $logDirSmb)) {
                New-Item -ItemType Directory -Force -Path $logDirSmb | Out-Null
            }

            $stateFileSmb = Join-Path $logDirSmb "active_train.json"
            $activePy = @(Get-CimInstance -CimSession $cim -ClassName Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue | Where-Object {
                $_.CommandLine -match "train_rec\.py|train_det\.py"
            })
            if ($activePy.Count -gt 0) {
                throw "A remote training python.exe (PID $(($activePy | ForEach-Object { $_.ProcessId }) -join ', ')) is already running on $FallbackIP! Run '-Action status' or '-Action stop-train' first."
            }

            $ts = Get-Date -Format "yyyyMMdd_HHmmss"
            $logRel = "output\logs\train_${taskName}_${ts}.log"
            $logFullWin = Join-Path $RemotePath $logRel

            $cmdLine = "cmd.exe /c `"cd /d `"$RemotePath`" && set PYTHONIOENCODING=utf-8&& $launcherCmd > `"$logFullWin`" 2>&1`""
            $cimResult = Invoke-CimMethod -CimSession $cim -ClassName Win32_Process -MethodName Create -Arguments @{
                CommandLine      = $cmdLine
                CurrentDirectory = $RemotePath
            }
            if ($cimResult.ReturnValue -ne 0) {
                throw "Win32_Process.Create failed with return code $($cimResult.ReturnValue)"
            }

            $os = Get-CimInstance -CimSession $cim -ClassName Win32_OperatingSystem
            $meta = @{
                taskType  = $taskName
                pid       = [int]$cimResult.ProcessId
                command   = $launcherCmd
                logFile   = $logRel
                startTime = (Get-Date -Format "o")
                host      = $os.CSName
                ip        = $FallbackIP
            }
            $meta | ConvertTo-Json | Set-Content -Path $stateFileSmb -Encoding UTF8

            Write-Host "[OK] Detached training started successfully on $($os.CSName) ($FallbackIP)!" -ForegroundColor Green
            Write-Host "  Task Type : $taskName"
            Write-Host "  PID       : $($cimResult.ProcessId)"
            Write-Host "  Command   : $launcherCmd"
            Write-Host "  Log File  : $logFullWin"
            Write-Host "Use '.\scripts\remote_4060.ps1 -Action logs' or '-Action status' to monitor progress." -ForegroundColor Cyan
        } finally {
            Remove-CimSession $cim
        }
    }

    "status" {
        Write-Header "Remote Training Status & RTX 4060 Telemetry"
        if ($DryRun) { break }
        $smbDest = Resolve-AccessibleSmbPath
        $cim = New-RemoteCimSession
        try {
            Write-Host "--- [1] GPU Telemetry (nvidia-smi) ---" -ForegroundColor Yellow
            $gpuRes = Invoke-RemoteSyncCmdViaCim -Cim $cim -SmbRoot $smbDest -CmdBody "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv" -TimeoutSec 30
            $gpuRes.Output.TrimEnd() -split "`r?`n" | ForEach-Object { Write-Host "  $_" }

            Write-Host "`n--- [2] Active Training State ---" -ForegroundColor Yellow
            $stateFileSmb = Join-Path $smbDest "output\logs\active_train.json"
            $pyProcs = @(Get-CimInstance -CimSession $cim -ClassName Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue | Where-Object {
                $_.CommandLine -match "train_rec\.py|train_det\.py"
            })
            if (Test-Path $stateFileSmb) {
                $state = Get-Content $stateFileSmb -Raw | ConvertFrom-Json
                $rootProc = Get-CimInstance -CimSession $cim -ClassName Win32_Process -Filter "ProcessId = $($state.pid)" -ErrorAction SilentlyContinue
                $isRunning = ($null -ne $rootProc) -or ($pyProcs.Count -gt 0)
                $statusText = if ($isRunning) { "RUNNING" } else { "COMPLETED / STOPPED" }
                Write-Host "  Status    : $statusText"
                Write-Host "  Task Type : $($state.taskType)"
                Write-Host "  Root PID  : $($state.pid)"
                if ($pyProcs.Count -gt 0) {
                    Write-Host "  Python PID: $(($pyProcs | ForEach-Object { $_.ProcessId }) -join ', ')"
                }
                Write-Host "  Started   : $($state.startTime)"
                Write-Host "  Log File  : $($state.logFile)"

                $logSmb = Join-Path $smbDest $state.logFile
                if (Test-Path $logSmb) {
                    Write-Host "`n--- [3] Recent Log Output (Last 15 lines) ---" -ForegroundColor Yellow
                    Get-Content $logSmb -Tail 15 -Encoding UTF8 | ForEach-Object { Write-Host "  $_" }
                }
            } else {
                Write-Host "  No active_train.json record found in $RemotePath\output\logs."
            }
        } finally {
            Remove-CimSession $cim
        }
    }

    "logs" {
        Write-Header "Streaming Latest Remote Training Logs (Tail $TailLines)"
        if ($DryRun) { break }
        $smbDest = Resolve-AccessibleSmbPath
        if ($null -ne $smbDest) {
            $logDir = Join-Path $smbDest "output\logs"
            $stateFile = Join-Path $logDir "active_train.json"
            $targetLog = $null
            if (Test-Path $stateFile) {
                $state = Get-Content $stateFile -Raw | ConvertFrom-Json
                $candidate = Join-Path $smbDest $state.logFile
                if (Test-Path $candidate) { $targetLog = $candidate }
            }
            if (-not $targetLog -and (Test-Path $logDir)) {
                $latest = Get-ChildItem "$logDir\*.log" -ErrorAction SilentlyContinue | Where-Object { $_.Name -notmatch "^_cim_cmd_" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
                if ($latest) { $targetLog = $latest.FullName }
            }
            if ($targetLog) {
                Write-Host "Log File: $targetLog" -ForegroundColor Yellow
                Write-Host "----------------------------------------------------------------------"
                Get-Content $targetLog -Tail $TailLines -Encoding UTF8
            } else {
                Write-Host "[WARN] No training log files found in $logDir." -ForegroundColor Yellow
            }
        }
    }

    "stop-train" {
        Write-Header "Stopping Active Remote Training Job"
        if ($DryRun) { break }
        $smbDest = Resolve-AccessibleSmbPath
        $cim = New-RemoteCimSession
        try {
            $stateFileSmb = Join-Path $smbDest "output\logs\active_train.json"
            if (Test-Path $stateFileSmb) {
                $state = Get-Content $stateFileSmb -Raw | ConvertFrom-Json
                Write-Host "Terminating process tree for PID $($state.pid) ($($state.taskType))..." -ForegroundColor Yellow
                [void](Invoke-RemoteSyncCmdViaCim -Cim $cim -SmbRoot $smbDest -CmdBody "taskkill /PID $($state.pid) /T /F" -TimeoutSec 20)
            }
            $pyProcs = @(Get-CimInstance -CimSession $cim -ClassName Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue | Where-Object {
                $_.CommandLine -match "train_rec\.py|train_det\.py"
            })
            foreach ($p in $pyProcs) {
                Write-Host "Terminating training python.exe PID $($p.ProcessId)..." -ForegroundColor Yellow
                [void](Invoke-CimMethod -InputObject $p -MethodName Terminate)
            }
            Start-Sleep -Seconds 1
            $gpuRes = Invoke-RemoteSyncCmdViaCim -Cim $cim -SmbRoot $smbDest -CmdBody "nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader" -TimeoutSec 20
            Write-Host "[OK] Training processes stopped. Current GPU memory state:" -ForegroundColor Green
            Write-Host "  $($gpuRes.Output.Trim())"
        } finally {
            Remove-CimSession $cim
        }
    }
}
