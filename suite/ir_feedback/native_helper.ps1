param([string]$RequestJson)

$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)

$machineCaptions = @('M1','M2','S3')
# BinderJet Unified's standard shell status display strings.
$m2StatusCaptions = @('DISCONNECTED','NO HOMING','HOMING','IDLE','MOVING','SERVICE',
    'RUNNING','AUTO','AUTO CLEANING','ERROR','ESTOP')

function ValueOf($item, [string]$name) {
    if ($null -eq $item) { return $null }
    if ($item -is [Collections.IDictionary]) { return $item[$name] }
    $property = $item.PSObject.Properties[$name]
    if ($null -ne $property) { return $property.Value }
    return $null
}

function EntriesOf($item) {
    if ($null -eq $item) { return }
    if ($item -is [Collections.IDictionary]) {
        foreach ($entry in $item.GetEnumerator()) { [PSCustomObject]@{Name=[string]$entry.Key; Value=$entry.Value} }
    } else {
        foreach ($property in $item.PSObject.Properties) { [PSCustomObject]@{Name=$property.Name; Value=$property.Value} }
    }
}

function HandleOf($handles, [string]$name) {
    $value = ValueOf $handles $name
    if ($null -eq $value) { return [IntPtr]::Zero }
    return [IntPtr][long]$value
}

function Visible($root, $window, $pidExpected) {
    return $window -ne [IntPtr]::Zero -and [BinderJetQueuedNavigation]::IsVisible($root, $window, $pidExpected)
}

function Owned($root, $window, $pidExpected) {
    return $window -ne [IntPtr]::Zero -and [BinderJetQueuedNavigation]::IsOwned($root, $window, $pidExpected)
}

function MachineKind([string]$text) {
    $matchesMachine = [regex]::Matches($text, '(?i)(?:^|[^A-Z0-9])(M1|S3)(?:$|[^A-Z0-9])')
    $families = @($matchesMachine | ForEach-Object { $_.Groups[1].Value.ToUpperInvariant() } | Select-Object -Unique)
    if ($families.Count -eq 1) { return [string]$families[0] }
    return 'unknown'
}

function AssertLabelIdentity($root, $pidExpected, $window, [string]$id) {
    $leaf = [BinderJetLeafMetadata]::LeafIdentity($root, $window, $pidExpected)
    if ([string]$leaf.id -cne $id -or [string]$leaf.class_name -notmatch '(?i)STATIC') {
        throw "The native label '$id' could not be verified."
    }
}

function ReadNativeLabel($root, $pidExpected, $window, [string]$id) {
    if ($id) { AssertLabelIdentity $root $pidExpected $window $id }
    return [BinderJetNativeProcess]::ReadText($root, $window, $pidExpected, $nativeWaitPolicy)
}

function VisibleGlobalLabels($root, $pidExpected, $controls, [string[]]$captions = @()) {
    foreach ($candidate in $controls) {
        if (-not $candidate.visible -or [string]$candidate.class_name -notmatch '(?i)STATIC') { continue }
        if ($captions.Count -gt 0 -and ([string]$candidate.text).Trim().ToUpperInvariant() -cnotin $captions) { continue }
        $window = [IntPtr][long]$candidate.hwnd
        $leaf = [BinderJetLeafMetadata]::LeafIdentity($root, $window, $pidExpected)
        if ([string]$leaf.id -cnotin @('labelTaskStatus','labelMachineName')) { continue }
        if ([string]$leaf.class_name -cne [string]$candidate.class_name -or
            -not [BinderJetQueuedNavigation]::IsShown($root, $window, $pidExpected)) {
            throw 'A global label changed during native discovery.'
        }
        @{hwnd=$candidate.hwnd;id=[string]$leaf.id;class_name=$leaf.class_name;visible=$true}
    }
}

function VisibleMachineLabel($root, $pidExpected, $controls, [string[]]$captions = $machineCaptions) {
    $labels = @(VisibleGlobalLabels $root $pidExpected $controls $captions)
    return UniqueVisibleRecord $labels 'labelMachineName' $false
}

function DiscoverNativeMachine($root, $pidExpected, [bool]$requireExact, [string[]]$captions = $machineCaptions) {
    $controls = @([BinderJetNativeProcess]::Enumerate($root, $pidExpected, $nativeWaitPolicy))
    $machines = @(foreach ($control in $controls) {
        if ($control.visible -and [string]$control.class_name -match '(?i)STATIC') {
            $value = ([string]$control.text).Trim().ToUpperInvariant()
            if ($value -cin $machineCaptions) { $value }
        }
    })
    if ($requireExact -or $machines -ccontains 'M2') {
        $label = VisibleMachineLabel $root $pidExpected $controls $captions
        if ($null -eq $label) { return 'unknown' }
        $value = ([BinderJetNativeProcess]::ReadText($root, [IntPtr][long]$label.hwnd, $pidExpected, $nativeWaitPolicy)).Trim().ToUpperInvariant()
        if ($value -cin $machineCaptions) { return $value }
        return 'unknown'
    }
    $families = @($machines | Select-Object -Unique)
    if ($families.Count -gt 1) { throw 'The selected window exposes conflicting machine labels.' }
    if ($families.Count -eq 1) { return [string]$families[0] }
    return 'unknown'
}

function NativeMachine($root, $pidExpected, $handles, [bool]$requireExact = $false) {
    $machineHandle = HandleOf $handles 'machine'
    if ($machineHandle -eq [IntPtr]::Zero) {
        if ($requireExact -and $request.machine -cne 'M2') {
            return DiscoverNativeMachine $root $pidExpected $true @()
        }
        return DiscoverNativeMachine $root $pidExpected $requireExact
    }
    if (-not (Owned $root $machineHandle $pidExpected)) { throw 'The cached machine label identity changed.' }
    $id = if ($requireExact) { 'labelMachineName' }
    $machine = (ReadNativeLabel $root $pidExpected $machineHandle $id).Trim().ToUpperInvariant()
    if ($machine -cnotin $machineCaptions) { throw 'The cached machine label no longer names a supported machine.' }
    return $machine
}

function CheckMachine($root, $pidExpected, $handles, [bool]$requireExact) {
    $script:controlWait = $true
    if ($request.machine -ceq 'M2') { $script:identityFailure = $true }
    $machine = NativeMachine $root $pidExpected $handles $requireExact
    if (($machine -ceq 'M2' -or ($request.machine -and ($requireExact -or $machine -cne 'unknown'))) -and
        $machine -cne [string]$request.machine) {
        $script:identityFailure = $true
        throw 'The selected native machine identity changed.'
    }
    $script:identityFailure = $false
    $script:controlWait = $false
    return $machine
}

function AssertControllerImage($pidExpected) {
    $script:identityFailure = $true
    $image = [string](Get-Process -Id $pidExpected).Path
    if ([string]::IsNullOrWhiteSpace($image) -or
        -not [string]::Equals($image, [string]$request.image_path, [StringComparison]::OrdinalIgnoreCase)) {
        throw "The selected $($request.machine) executable path changed."
    }
    $script:identityFailure = $false
}

function AssertAutomatic($root, $pidExpected, $handles) {
    $script:controlWait = $true
    $stateHandle = HandleOf $handles 'state'
    if (-not (Owned $root $stateHandle $pidExpected)) { throw 'A verified task-state label is required before an IR edit or Save.' }
    $id = if ($request.machine -ceq 'M2') { 'labelTaskStatus' }
    $state = (ReadNativeLabel $root $pidExpected $stateHandle $id).Trim()
    if ($state -notin @('AUTO','RUNNING')) { throw 'Automatic recipe updates require a fresh AUTO/RUNNING state.' }
    if ($nativeWaitPolicy -eq [BinderJetWaitPolicy]::Bounded -and [BinderJetQueuedNavigation]::IsUserEditing($root, $pidExpected)) { throw 'The user is editing a target field; automatic Save is suspended.' }
    $script:controlWait = $false
}

function ReadSequenceInventory([scriptblock]$read, [bool]$retryVisibilityChange) {
    try {
        return & $read
    } catch {
        $message = $_.Exception.GetBaseException().Message
        if (-not $retryVisibilityChange -or $message -cnotin @(
                'A native discovery candidate is no longer a visible supported leaf.',
                'A native leaf changed visibility/class during metadata collection.')) { throw }
    }
    # Restart the entire read after a transient leaf visibility change.
    Start-Sleep -Milliseconds 100
    return & $read
}

function ClickNavigation($root, $pidExpected, $handles, [string]$name) {
    $key = if ($name -eq 'btnSequences') { 'sequences' } else { throw 'Unsupported navigation.' }
    $button = HandleOf $handles $key
    $waitsForResponse = $nativeWaitPolicy -eq [BinderJetWaitPolicy]::WaitForResponse
    if ($button -eq [IntPtr]::Zero) {
        $button = ReadSequenceInventory { [BinderJetNativeProcess]::FindNavigation($root, $pidExpected, $name, $nativeWaitPolicy) } $waitsForResponse
    }
    if (-not $waitsForResponse -and [BinderJetQueuedNavigation]::IsUserEditing($root, $pidExpected)) {
        $script:controlWait = $true
        throw 'The user is editing a target field; automatic page navigation is suspended.'
    }
    [BinderJetQueuedNavigation]::Click($root, $button, $pidExpected, $nativeWaitPolicy)
    if ($waitsForResponse) { return }
    Start-Sleep -Milliseconds 100
    if (-not [BinderJetQueuedNavigation]::Responsive($root, $pidExpected, 250, $nativeWaitPolicy)) { throw 'The target did not acknowledge queued page navigation.' }
}

function FreshLogHint([string]$machine) {
    # Coordinates only, never temperature. Recheck inside this native-only
    # helper immediately before edit/Save: a layer can advance after Python's
    # preflight while the previous temperature remains valid in the row cache.
    if ($machine -cnotin $machineCaptions -or [string]::IsNullOrWhiteSpace([string]$request.image_path)) { return $null }
    $stream = $null
    try {
        $directory = [IO.Path]::Combine([IO.Path]::GetDirectoryName([string]$request.image_path), 'Logs')
        if (-not [IO.Directory]::Exists($directory)) { return $null }
        $selected = $null; $count = 0
        foreach ($path in [IO.Directory]::EnumerateFiles($directory, ('*_' + $machine + '.log'))) {
            if (++$count -gt 4096) { break }
            $file = New-Object IO.FileInfo($path)
            if ($null -eq $selected -or $file.LastWriteTimeUtc -gt $selected.LastWriteTimeUtc) { $selected = $file }
        }
        if ($null -eq $selected) { return $null }
        $age = ([DateTime]::UtcNow - $selected.LastWriteTimeUtc).TotalSeconds
        if ($age -lt -5 -or $age -gt 15) { return $null }
        $stream = [IO.File]::Open($selected.FullName, [IO.FileMode]::Open, [IO.FileAccess]::Read, ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
        [void]$stream.Seek([Math]::Max(0, $stream.Length - 262144), [IO.SeekOrigin]::Begin)
        $buffer = New-Object byte[] 262144; $read = 0
        while ($read -lt $buffer.Length) {
            $part = $stream.Read($buffer, $read, $buffer.Length - $read)
            if ($part -eq 0) { break }; $read += $part
        }
        $hint = $null
        foreach ($line in ([Text.Encoding]::UTF8.GetString($buffer, 0, $read) -split "`n")) {
            if ($line -notmatch 'AUTO') { continue }
            if ($line.Contains('AutoPrint started!')) { $hint = $null }
            if ($line -match '\bLayer:\s*(\d+)\s*->\s*Current Z\s*=') { $hint = [int]$matches[1] }
            if ($line.Contains('AutoPrint finished!') -or $line.Contains('AutoPrint cancelled.') -or $line.Contains('Stopping printing as requested.')) { $hint = $null }
        }
        return $hint
    } catch { return $null }
    finally { if ($null -ne $stream) { $stream.Dispose() } }
}

function SelectJobProofLog([string]$directory, [string]$machine) {
    $selected=$null; $count=0
    foreach ($candidate in [IO.Directory]::EnumerateFiles($directory, ('*_'+$machine+'.log'))) {
        if (++$count -gt 4096) { StopObservation 'Controller log inventory exceeds its bound.' }
        $file=New-Object IO.FileInfo($candidate)
        if ($null -eq $selected -or $file.LastWriteTimeUtc -gt $selected.LastWriteTimeUtc -or
            ($file.LastWriteTimeUtc -eq $selected.LastWriteTimeUtc -and [string]::CompareOrdinal($file.FullName,$selected.FullName) -gt 0)) { $selected=$file }
    }
    return $selected
}

function ReadJobProofRange([IO.FileStream]$stream, [long]$start, [int]$count) {
    $bytes = New-Object byte[] $count
    [void]$stream.Seek($start, [IO.SeekOrigin]::Begin)
    $read = 0
    while ($read -lt $count) {
        $part = $stream.Read($bytes, $read, $count - $read)
        if ($part -eq 0) { StopObservation 'Incomplete controller job log read.' }
        $read += $part
    }
    return ,$bytes
}

function SameJobPrefix([byte[]]$first, [byte[]]$buffer) {
    if ($buffer.Length -lt $first.Length) { return $false }
    # ISO-8859-1 maps every byte to one distinct code unit. Ordinal comparison
    # preserves NULs and arbitrary bytes without two multi-MiB Base64 strings.
    $encoding = [Text.Encoding]::GetEncoding(28591)
    for ($i = 0; $i -lt $first.Length; $i += 32768) {
        $count = [Math]::Min(32768, $first.Length - $i)
        if (-not [string]::Equals($encoding.GetString($first, $i, $count),
                $encoding.GetString($buffer, $i, $count), [StringComparison]::Ordinal)) { return $false }
    }
    return $true
}

function AssertJobProof($proof, [int]$index, [switch]$AfterIrEdit) {
    # The Python reader binds its parsed job context to this exact consumed
    # window. Verify it and the captured tail before changing the IR input.
    # No wall-clock or same-layer guess can authorize a different run.
    if ($null -eq $proof) { StopObservation 'Current job proof is unavailable; waiting for a verified run.' }
    $path = [string](ValueOf $proof 'path')
    $expectedHash = [string](ValueOf $proof 'sha256')
    $run = [string](ValueOf $proof 'run_key')
    $offset = ValueOf $proof 'offset'; $start = ValueOf $proof 'start'; $layer = ValueOf $proof 'layer'
    if ($expectedHash -cnotmatch '^[0-9a-f]{64}$' -or $run -cnotmatch '^[0-9a-f]{64}$' -or
        ($offset -isnot [int] -and $offset -isnot [long]) -or ($start -isnot [int] -and $start -isnot [long]) -or
        ($layer -isnot [int] -and $layer -isnot [long]) -or $start -lt 0 -or $offset -le $start -or
        ($offset - $start) -gt 8388608 -or $layer -lt 0 -or $layer -gt 1000000) { throw 'Invalid bounded job proof.' }
    $stream = $null; $sha = $null
    try {
        $directory = [IO.Path]::Combine([IO.Path]::GetDirectoryName([string]$request.image_path), 'Logs')
        if ($request.machine -cnotin $machineCaptions -or [string]::IsNullOrWhiteSpace($path) -or
            -not [string]::Equals([IO.Path]::GetFullPath([IO.Path]::GetDirectoryName($path)), [IO.Path]::GetFullPath($directory), [StringComparison]::OrdinalIgnoreCase)) { throw 'Job proof is outside the selected controller log directory.' }
        $selected=SelectJobProofLog $directory ([string]$request.machine)
        if ($null -eq $selected -or -not [string]::Equals($selected.FullName, [IO.Path]::GetFullPath($path), [StringComparison]::OrdinalIgnoreCase)) { StopObservation 'The selected controller job log changed.' }
        $sharing = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        $current = $selected
        $first = $null
        # Reopen the log to verify the common bytes and capture a fresh tail.
        # Bytes appended after the second snapshot belong to the next observation.
        for ($pass = 0; $pass -lt 2; $pass++) {
            if ($pass -eq 1) {
                $current = SelectJobProofLog $directory ([string]$request.machine)
                if ($null -eq $current -or $current.FullName -cne $selected.FullName -or
                    $current.CreationTimeUtc.Ticks -ne $selected.CreationTimeUtc.Ticks -or
                    $current.Length -lt $length) { StopObservation 'Controller log selection changed during verification.' }
            }
            $selectedLength = $current.Length
            $stream = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, $sharing)
            if ($AfterIrEdit) { AssertSourceIdentity $stream $proof 'controller job log' }
            $length = $stream.Length
            if ($length -lt $selectedLength -or $length -lt $offset -or ($length - $offset) -gt 1048576) { StopObservation 'Controller job log was replaced or advanced beyond the verification bound.' }
            $buffer = ReadJobProofRange $stream $start ([int]($length - $start))
            if ($stream.Length -lt $length) { StopObservation 'Controller job log length changed.' }
            $stream.Dispose(); $stream = $null
            if ($pass -eq 0) { $first = $buffer }
        }
        $prefixLength = [int]($offset - $start)
        $sha = [Security.Cryptography.SHA256]::Create()
        $prefix = ([BitConverter]::ToString($sha.ComputeHash($buffer, 0, $prefixLength))).Replace('-','').ToLowerInvariant()
        if ($prefix -cne $expectedHash -or -not (SameJobPrefix $first $buffer)) { StopObservation 'Controller job evidence changed after calculation.' }
        if ($buffer[$buffer.Length - 1] -ne 10) { StopObservation 'Incomplete controller job log tail.' }
        $tail = [Text.Encoding]::UTF8.GetString($buffer, $prefixLength, [int]($length - $offset))
        foreach ($line in ($tail -split "`n")) {
            if ($line -notmatch 'AUTO') { continue }
            if ($line.Contains('AutoPrint started!') -or $line.Contains('AutoPrint finished!') -or
                $line.Contains('AutoPrint cancelled.') -or $line.Contains('Stopping printing as requested.')) { StopObservation 'Printing job changed after calculation; old decision discarded.' }
            if ($line -match '\bLayer:\s*(\d+)\s*->\s*Current Z\s*=') { $layer = [long]$matches[1] }
        }
        # A later layer in this same run cannot invalidate an already admitted edit.
        $upper = if ($AfterIrEdit) { 1000000 } else { $index+1 }
        if ($layer -lt $index -or $layer -gt $upper) { StopObservation 'The production layer advanced beyond the completed CSV decision.' }
    } catch {
        if ($script:observationWait) { throw }
        StopObservation ('Current controller job could not be verified: ' + $_.Exception.Message)
    } finally {
        if ($null -ne $sha) { $sha.Dispose() }
        if ($null -ne $stream) { $stream.Dispose() }
    }
}

function FiniteNumber([string]$text) {
    $number = 0.0
    if (-not [double]::TryParse($text.Replace(',','.'), [Globalization.NumberStyles]::Float,
        [Globalization.CultureInfo]::InvariantCulture, [ref]$number) -or [double]::IsNaN($number) -or [double]::IsInfinity($number)) {
        throw 'A finite numeric IR/temperature value is required.'
    }
    return $number
}

function StopObservation([string]$message) {
    # Only explicit read-only evidence changes get the recoverable type.
    # Unknown I/O/helper failures retain their original terminal classification.
    $script:observationWait = $true
    throw $message
}

function StopDeadline([string]$message) {
    $script:deadlineWait = $true
    throw $message
}

function AssertSourceIdentity([IO.FileStream]$stream, $token, [string]$source) {
    # Windows PowerShell 5.1 already wraps this API for hard-link inspection.
    # Query the open handle itself, without a compiler or a separate path lookup.
    $getInfo = [Microsoft.PowerShell.Commands.InternalSymbolicLinkLinkCodeMethods].GetMethod(
        'GetFileInformationByHandle', [Reflection.BindingFlags]'Static,NonPublic')
    $arguments = [object[]]@($stream.SafeFileHandle.DangerousGetHandle(), $null)
    $device = [string](ValueOf $token 'st_dev')
    $inode = [string](ValueOf $token 'st_ino')
    if ($device -cnotmatch '^[0-9]{1,20}$' -or $inode -cnotmatch '^[1-9][0-9]{0,19}$' -or
        $null -eq $getInfo -or -not $getInfo.Invoke($null, $arguments)) {
        StopObservation "$source file identity is unavailable."
    }
    # Python can return a 64-bit volume serial. This API reports its low 32 bits.
    $info = $arguments[1]
    $index = ([uint64]$info.FileIndexHigh -shl 32) -bor [uint64]$info.FileIndexLow
    if ($info.VolumeSerialNumber -ne ([uint64]::Parse($device) -band [uint32]::MaxValue) -or
        $index.ToString() -cne $inode) { StopObservation "The selected $source was replaced." }
}

function CsvContentHash([string]$path, [long]$expectedSize, [switch]$AfterIrEdit, $prefix = $null) {
    if ($expectedSize -le 0 -or $expectedSize -gt 33554432) { throw 'Monitoring CSV content verification exceeds its bounded size.' }
    $stream = $null; $sha = $null
    try {
        $stream = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
        $length = $stream.Length
        $limit = $expectedSize + 1
        if ($null -ne $prefix) {
            AssertSourceIdentity $stream $prefix.token 'Monitoring CSV'
            if ($length -lt $prefix.length -or $length -gt 33554432) { StopObservation 'Monitoring CSV size changed outside the verification bounds.' }
            $limit = $expectedSize
        } elseif ($length -ne $expectedSize) {
            if ($AfterIrEdit -and $length -gt $expectedSize) { return $null }
            StopObservation 'Monitoring CSV size changed before content verification.'
        }
        $sha = [Security.Cryptography.SHA256]::Create()
        $buffer = New-Object byte[] 65536
        [long]$count = 0
        while ($count -lt $limit) {
            $part = $stream.Read($buffer, 0, [int][Math]::Min($buffer.Length, $limit - $count))
            if ($part -eq 0) { break }
            $count += $part
            if ($count -gt $expectedSize) {
                if ($AfterIrEdit) { return $null }
                StopObservation 'Monitoring CSV grew during content verification.'
            }
            [void]$sha.TransformBlock($buffer, 0, $part, $buffer, 0)
        }
        $end = $stream.Length
        if ($count -ne $expectedSize -or $end -lt $length -or $end -gt 33554432) { StopObservation 'Monitoring CSV changed during content verification.' }
        if ($null -ne $prefix) {
            $prefix.length = $end
        } elseif ($end -ne $expectedSize) {
            if ($AfterIrEdit) { return $null }
            StopObservation 'Monitoring CSV changed during content verification.'
        }
        [void]$sha.TransformFinalBlock([byte[]]@(), 0, 0)
        return ([BitConverter]::ToString($sha.Hash)).Replace('-', '').ToLowerInvariant()
    } finally {
        if ($null -ne $sha) { $sha.Dispose() }
        if ($null -ne $stream) { $stream.Dispose() }
    }
}

function AssertCsvFile($token, $observation, [switch]$AfterIrEdit) {
    $script:observationWait = $false
    $script:deadlineWait = $false
    $path = [string](ValueOf $token 'path')
    if ([string]::IsNullOrWhiteSpace($path) -or [IO.Path]::GetFileName($path) -notmatch '^LayerDatasheet_\d{8}_\d{6}\.csv$') { throw 'A verified Monitoring CSV token is required.' }
    $expectedHash = [string](ValueOf $token 'sha256')
    if ($expectedHash -cnotmatch '^[0-9a-f]{64}$') { throw 'A SHA256-bound Monitoring CSV token is required.' }
    $sizeValue = ValueOf $token 'size'
    if ($sizeValue -isnot [int] -and $sizeValue -isnot [long]) { throw 'An integer Monitoring CSV size is required.' }
    $expectedSize = [long]$sizeValue
    if ($expectedSize -le 0 -or $expectedSize -gt 33554432) { throw 'Monitoring CSV exceeds the content verification bound.' }
    $mtimeValue = ValueOf $token 'mtime_ticks'
    if ($mtimeValue -isnot [int] -and $mtimeValue -isnot [long]) { throw 'Integer Monitoring CSV UTC ticks are required.' }
    $expectedMtime = [long]$mtimeValue
    if ($expectedMtime -le 0 -or $expectedMtime -gt [DateTime]::MaxValue.Ticks) { throw 'Monitoring CSV UTC ticks are outside the supported range.' }
    $file = New-Object IO.FileInfo($path)
    $file.Refresh()
    $changed = -not $file.Exists -or $file.Length -ne $expectedSize -or $file.LastWriteTimeUtc.Ticks -ne $expectedMtime
    if ($changed -and -not $AfterIrEdit) {
        StopObservation 'The Monitoring CSV changed after the decision; no settings were saved.'
    }
    # Reopen for the second pass so an atomic replacement cannot leave both
    # checks reading an old, still-open handle. This is bounded evidence,
    # not an atomic lock with the later device operation.
    for ($pass = 0; -not $changed -and $pass -lt 2; $pass++) {
        # A null digest signals growth during a strict post-edit read.
        $hash = CsvContentHash $path $expectedSize -AfterIrEdit:$AfterIrEdit
        if ($null -ne $hash -and $hash -cne $expectedHash) { StopObservation 'The Monitoring CSV content changed after the decision.' }
        $file.Refresh()
        $changed = $null -eq $hash -or -not $file.Exists -or $file.Length -ne $expectedSize -or $file.LastWriteTimeUtc.Ticks -ne $expectedMtime
        if ($changed -and -not $AfterIrEdit) { StopObservation 'The Monitoring CSV changed during verification.' }
    }
    $finished = ValueOf $token 'finished_ticks'
    if (($finished -isnot [int] -and $finished -isnot [long]) -or $finished -le 0 -or $finished -gt [DateTime]::MaxValue.Ticks) { throw 'A valid integer completed-row UTC timestamp is required.' }
    if (-not $AfterIrEdit) {
        AssertJobProof (ValueOf $token 'job') ([int]$observation.row_index)
    } elseif ($changed) {
        # Only a changed post-edit snapshot needs this proof. Reopen twice and
        # hash exactly the bytes used for the decision. Newly appended bytes
        # belong to the next observation, including an unfinished next row.
        if (-not $file.Exists -or $file.Length -lt $expectedSize -or $file.Length -gt 33554432) {
            StopObservation 'The Monitoring CSV disappeared, shrank or exceeded its size bound.'
        }
        $prefix = @{token=$token;length=$file.Length}
        for ($pass = 0; $pass -lt 2; $pass++) {
            if ((CsvContentHash $path $expectedSize -prefix $prefix) -cne $expectedHash) { StopObservation 'The admitted Monitoring CSV content changed.' }
            $file.Refresh()
            if (-not $file.Exists -or $file.Length -lt $prefix.length -or $file.Length -gt 33554432) { StopObservation 'The Monitoring CSV changed during prefix verification.' }
            $prefix.length = $file.Length
        }
        AssertJobProof (ValueOf $token 'job') ([int]$observation.row_index) -AfterIrEdit
    }
    # Last check after the bounded reads. A future clock is a
    # different observation fault and does not grant history retention.
    $now = [DateTime]::UtcNow
    $fileAge = ($now - $file.LastWriteTimeUtc).TotalSeconds
    $rowAge = ($now.Ticks - [long]$finished) / 10000000.0
    if ($fileAge -lt -2 -or $rowAge -lt -2) { StopObservation 'The completed CSV clock is ahead; waiting for a verified new observation.' }

}

function UniqueVisibleRecord($records, [string]$id, [bool]$required) {
    $found = @($records | Where-Object { $_.visible -and [string]$_.id -ceq $id })
    if ($found.Count -gt 1 -or ($required -and $found.Count -ne 1)) { throw "A unique visible control '$id' is required." }
    if ($found.Count -eq 1) { return $found[0] }
    return $null
}

function UniqueRecord($records, [string]$id) {
    $found = @($records | Where-Object { [string]$_.id -ceq $id })
    if ($found.Count -gt 1) { throw "Control '$id' is ambiguous." }
    if ($found.Count -eq 1) { return $found[0] }
    return $null
}

function ReadFields($root, $pidExpected, $fieldMap, $scope = [IntPtr]::Zero) {
    $entries = @(EntriesOf $fieldMap)
    if ($entries.Count -eq 0 -or $entries.Count -gt 256) { throw 'The native Sequence field map is empty or exceeds its bound.' }
    $values = @{}
    foreach ($entry in $entries) {
        if ([string]::IsNullOrWhiteSpace($entry.Name) -or $values.ContainsKey($entry.Name)) { throw 'The native Sequence field map has a blank/duplicate ID.' }
        $window = [IntPtr][long](ValueOf $entry.Value 'hwnd'); $kind = [string](ValueOf $entry.Value 'kind')
        if ($scope -ne [IntPtr]::Zero -and -not [BinderJetLeafMetadata]::IsDescendant($root, $scope, $window, $pidExpected)) { throw 'A native Sequence input left its verified view scope.' }
        # Read itself verifies owned EDIT / BUTTON+CHECKBUTTON role, including
        # after the value/state read. Avoid a duplicate COM role lookup here.
        if ($kind -notin @('text','toggle')) { throw 'A native Sequence input no longer has its verified kind.' }
        $values[$entry.Name] = [BinderJetNativeFields]::Read($root, $window, $pidExpected, $kind, $nativeWaitPolicy)
    }
    return $values
}

function AssertOtherFields($actual, $baseline) {
    $before = @{}
    foreach ($entry in @(EntriesOf $baseline)) { if ($entry.Name -cne 'textBoxHeatingOutput') { $before[$entry.Name] = [string]$entry.Value } }
    $now = @{}
    foreach ($entry in @(EntriesOf $actual)) { if ($entry.Name -cne 'textBoxHeatingOutput') { $now[$entry.Name] = [string]$entry.Value } }
    if ($before.Count -eq 0 -or $before.Count -ne $now.Count) { throw 'The Sequence input set changed; no automatic Save is allowed.' }
    foreach ($key in $before.Keys) { if (-not $now.ContainsKey($key) -or [string]$now[$key] -cne [string]$before[$key]) { throw "A non-IR Sequence input changed ('$key'); no automatic Save is allowed." } }
}

function ImportBundledBridge([string]$path) {
    # Pin the reviewed bridge bytes, including for Internet-zone downloads.
    # Rebuilding UiaBridge.dll requires review and updating this digest.
    $expected = 'bbf01aea6655a29f508a6060b094f403cf791c6ad7dd1a6df692522072b804ab'
    $stream = $null; $sha = $null
    try {
        if (-not [IO.File]::Exists($path)) { throw 'Bundled UI bridge file is missing.' }
        $stream = [IO.File]::Open($path, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read)
        $size = $stream.Length
        if ($size -le 0 -or $size -gt 1048576) { throw 'Bundled UI bridge exceeds its verified size bound.' }
        $bytes = New-Object byte[] ([int]$size)
        $read = 0
        while ($read -lt $bytes.Length) {
            $part = $stream.Read($bytes, $read, $bytes.Length - $read)
            if ($part -eq 0) { throw 'Bundled UI bridge is truncated.' }
            $read += $part
        }
        if ($stream.Length -ne $size) { throw 'Bundled UI bridge changed during verification.' }
        $sha = [Security.Cryptography.SHA256]::Create()
        $digest = ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '').ToLowerInvariant()
        if ($digest -cne $expected) { throw 'Bundled UI bridge SHA-256 verification failed. Extract the complete trusted release again.' }
    } finally {
        if ($null -ne $sha) { $sha.Dispose() }
        if ($null -ne $stream) { $stream.Dispose() }
    }
    # Dependencies are Windows framework assemblies, never arbitrary package paths.
    Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, Accessibility
    [void][Reflection.Assembly]::Load([byte[]]$bytes)
}


function SequenceMetadata($root, $pidExpected) {
    $script:controlWait = $true
    $saveVisible = $false
    foreach ($control in @([BinderJetNativeProcess]::Enumerate($root, $pidExpected, $nativeWaitPolicy))) {
        if ($control.visible -and [string]$control.class_name -match '(?i)BUTTON' -and
            ([string]$control.text).Trim() -ieq 'Save') { $saveVisible = $true }
    }
    if (-not $saveVisible) { throw 'The Sequence Save button is not visible; leaf metadata was not collected.' }
    return @([BinderJetLeafMetadata]::Collect($root, $pidExpected))
}

function ScopeProof($root, $pidExpected, $handles) {
    $scope = HandleOf $handles 'scope'
    $scopeId = [BinderJetLeafMetadata]::ScopeIdentity($root, $scope, $pidExpected)
    $proof = @{scope_hwnd=$scope.ToInt64(); scope_class=[string]$scopeId.class_name; scope_parent=[long]$scopeId.parent; scope_thread=[long]$scopeId.thread; scope_control_id=[int]$scopeId.control_id}
    foreach ($name in @('ir','save','machine','state')) {
        $window = HandleOf $handles $name
        $leaf = [BinderJetLeafMetadata]::LeafIdentity($root, $window, $pidExpected)
        $expectedId = (@{ir='textBoxHeatingOutput';save='btnSave';machine='labelMachineName';state='labelTaskStatus'})[$name]
        if ([string]$leaf.id -cne $expectedId) { throw 'An audited anchor AutomationId changed during preparation.' }
        if ($name -in @('machine','state') -and [string]$leaf.class_name -notmatch '(?i)STATIC') { throw 'An audited global label class changed.' }
        $proof[$name + '_hwnd'] = $window.ToInt64()
        $proof[$name + '_class'] = [string]$leaf.class_name
        $proof[$name + '_id'] = [string]$leaf.id
        if ($name -in @('machine','state')) {
            $proof[$name + '_parent'] = [long]$leaf.parent
            $proof[$name + '_thread'] = [long]$leaf.thread
            $proof[$name + '_control_id'] = [int]$leaf.control_id
        }
    }
    return $proof
}

function AssertProofShape($handles) {
    $proof = ValueOf $handles 'scope_proof'
    if ($null -eq $proof) { throw 'Audited identity proof is unavailable.' }
    foreach ($key in @('scope_hwnd','scope_parent','scope_thread','scope_control_id','scope_class',
        'ir_hwnd','ir_class','ir_id','save_hwnd','save_class','save_id',
        'machine_hwnd','machine_class','machine_id','machine_parent','machine_thread','machine_control_id',
        'state_hwnd','state_class','state_id','state_parent','state_thread','state_control_id')) {
        if ($null -eq (ValueOf $proof $key)) { throw 'Audited identity proof is incomplete.' }
    }
    foreach ($key in @('scope_hwnd','scope_parent','scope_thread','ir_hwnd','save_hwnd',
        'machine_hwnd','machine_parent','machine_thread','state_hwnd','state_parent','state_thread')) {
        if ([long](ValueOf $proof $key) -le 0) { throw 'Audited identity proof is invalid.' }
    }
    foreach ($key in @('scope_class','ir_class','save_class','machine_class','state_class')) {
        if ([string]::IsNullOrWhiteSpace([string](ValueOf $proof $key))) { throw 'Audited identity class is missing.' }
    }
    foreach ($pair in @(@('ir','textBoxHeatingOutput'),@('save','btnSave'),@('machine','labelMachineName'),@('state','labelTaskStatus'))) {
        if ([string](ValueOf $proof ($pair[0] + '_id')) -cne $pair[1]) { throw 'Audited identity AutomationId is invalid.' }
    }
}

function AssertGlobalProof($root, $pidExpected, $handles) {
    AssertProofShape $handles
    $proof = ValueOf $handles 'scope_proof'
    foreach ($name in @('machine','state')) {
        $window = HandleOf $handles $name
        if ($window -eq [IntPtr]::Zero -or $window.ToInt64() -ne [long](ValueOf $proof ($name + '_hwnd'))) { throw 'An audited global anchor changed.' }
        $leaf = [BinderJetLeafMetadata]::LeafIdentity($root, $window, $pidExpected)
        if ([string]$leaf.class_name -cne [string](ValueOf $proof ($name + '_class')) -or
            [string]$leaf.id -cne [string](ValueOf $proof ($name + '_id')) -or
            [long]$leaf.parent -ne [long](ValueOf $proof ($name + '_parent')) -or
            [long]$leaf.thread -ne [long](ValueOf $proof ($name + '_thread')) -or
            [int]$leaf.control_id -ne [int](ValueOf $proof ($name + '_control_id'))) { throw 'An audited global anchor identity changed.' }
    }
}

function ScopeStructureMatches($root, $pidExpected, $handles) {
    AssertProofShape $handles
    $proof = ValueOf $handles 'scope_proof'
    if ($null -eq $proof) { throw 'Audited Sequence scope proof is unavailable.' }
    $scope = HandleOf $handles 'scope'; $ir = HandleOf $handles 'ir'; $save = HandleOf $handles 'save'
    if ($scope -eq $root -or $ir -eq $root -or $save -eq $root -or
        $scope -eq $ir -or $scope -eq $save -or $ir -eq $save) {
        throw 'The audited Sequence scope and leaf handles are malformed.'
    }
    foreach ($name in @('scope','ir','save')) {
        $window = HandleOf $handles $name
        if ($window -eq [IntPtr]::Zero -or $window.ToInt64() -ne [long](ValueOf $proof ($name + '_hwnd'))) { throw 'Audited Sequence proof and handles disagree.' }
    }
    return [BinderJetLeafMetadata]::ScopeStructureMatches($root, (HandleOf $handles 'scope'),
        (HandleOf $handles 'ir'), (HandleOf $handles 'save'), $pidExpected,
        [string](ValueOf $proof 'scope_class'), [long](ValueOf $proof 'scope_parent'),
        [long](ValueOf $proof 'scope_thread'), [int](ValueOf $proof 'scope_control_id'),
        [string](ValueOf $proof 'ir_class'), [string](ValueOf $proof 'save_class'))
}

function VisibleReaudit($root, $pidExpected, $handles) {
    # Only called for missing proof or positively identified structural staleness.
    # This old collector admits visible controls only and never opens a view.
    $hasProof = $null -ne (ValueOf $handles 'scope_proof')
    if ($hasProof) {
        AssertGlobalProof $root $pidExpected $handles
        AssertAutomatic $root $pidExpected $handles
    }
    $script:controlWait = $true
    $records = @(SequenceMetadata $root $pidExpected)
    $fresh = PreparedControl $root $pidExpected $records
    if ($hasProof) {
        foreach ($name in @('machine','state')) {
            if ((HandleOf $fresh.handles $name) -ne (HandleOf $handles $name)) { throw 'Visible re-audit changed an audited global anchor.' }
        }
        AssertGlobalProof $root $pidExpected $handles
    }
    AssertAutomatic $root $pidExpected $fresh.handles
    $script:controlWait = $true
    $fresh.state = ([BinderJetNativeProcess]::ReadText($root, (HandleOf $fresh.handles 'state'), $pidExpected, $nativeWaitPolicy)).Trim()
    if ($fresh.state -notin @('AUTO','RUNNING')) { throw 'Automatic recipe updates require a fresh AUTO/RUNNING state.' }
    return $fresh
}

function AssertScopeProof($root, $pidExpected, $handles) {
    AssertGlobalProof $root $pidExpected $handles
    $proof = ValueOf $handles 'scope_proof'
    if ($null -eq $proof) { throw 'A previously audited Sequence scope proof is required.' }
    $scope = HandleOf $handles 'scope'
    if ($scope -eq [IntPtr]::Zero -or $scope -eq $root -or $scope.ToInt64() -ne [long](ValueOf $proof 'scope_hwnd')) { throw 'The audited Sequence scope changed.' }
    $scopeId = [BinderJetLeafMetadata]::ScopeIdentity($root, $scope, $pidExpected)
    if ([string]$scopeId.class_name -cne [string](ValueOf $proof 'scope_class') -or
        [long]$scopeId.parent -ne [long](ValueOf $proof 'scope_parent') -or
        [long]$scopeId.thread -ne [long](ValueOf $proof 'scope_thread') -or
        [int]$scopeId.control_id -ne [int](ValueOf $proof 'scope_control_id')) { throw 'The audited Sequence scope identity changed.' }
    foreach ($name in @('ir','save')) {
        $window = HandleOf $handles $name
        if ($window -eq [IntPtr]::Zero -or $window.ToInt64() -ne [long](ValueOf $proof ($name + '_hwnd'))) { throw 'An audited native anchor changed.' }
        $leaf = [BinderJetLeafMetadata]::LeafIdentity($root, $window, $pidExpected)
        if ([string]$leaf.class_name -cne [string](ValueOf $proof ($name + '_class')) -or
            [string]$leaf.id -cne [string](ValueOf $proof ($name + '_id'))) { throw 'An audited native anchor identity changed.' }
    }
    $ir = HandleOf $handles 'ir'; $save = HandleOf $handles 'save'
    if ([BinderJetLeafMetadata]::CommonAncestor($root, $ir, $save, $pidExpected) -ne $scope) { throw 'IR and Save left the audited Sequence scope.' }
    [BinderJetNativeFields]::ValidateWritableIr($root, $ir, $pidExpected)
    [BinderJetNativeFields]::ValidateSave($root, $save, $pidExpected)
}

function ScopedInventorySignature($records) {
    return (@($records | Sort-Object { [long]$_.hwnd } | ForEach-Object {
        @([long]$_.hwnd, [string]$_.class_name, [string]$_.id, [bool]$_.enabled)
    }) | ConvertTo-Json -Depth 6 -Compress)
}

function ScopedPreparedControl($root, $pidExpected, $handles) {
    $script:controlWait = $true
    AssertScopeProof $root $pidExpected $handles
    $machine = NativeMachine $root $pidExpected $handles
    if ($machine -cnotin $machineCaptions -or $machine -cne [string]$request.machine) { $script:identityFailure = $true; throw 'The selected machine identity changed.' }
    AssertAutomatic $root $pidExpected $handles
    $script:controlWait = $true
    $scope = HandleOf $handles 'scope'
    $records = @([BinderJetLeafMetadata]::CollectScoped($root, $scope, $pidExpected))
    if ($records.Count -eq 0 -or $records.Count -gt 900) { throw 'A complete bounded Sequence inventory is required.' }
    $ir = UniqueRecord $records 'textBoxHeatingOutput'
    $save = UniqueRecord $records 'btnSave'
    if ($null -eq $ir -or $null -eq $save -or [long]$ir.hwnd -ne (HandleOf $handles 'ir').ToInt64() -or
        [long]$save.hwnd -ne (HandleOf $handles 'save').ToInt64()) { throw 'The audited IR or Save is hidden or changed.' }
    $map = @{}
    foreach ($record in $records) {
        $window = [IntPtr][long]$record.hwnd
        $kind = [BinderJetNativeFields]::Kind($root, $window, $pidExpected)
        if ($kind -notin @('text','toggle')) { continue }
        $id = [string]$record.id
        if ([string]::IsNullOrWhiteSpace($id) -or $map.ContainsKey($id)) { throw 'A Sequence input has a blank or duplicate AutomationId.' }
        $map[$id] = @{hwnd=$window.ToInt64();kind=$kind}
    }
    if ($map.Count -gt 256 -or -not $map.ContainsKey('textBoxHeatingOutput')) { throw 'The bounded Sequence input map is incomplete.' }
    $fields = ReadFields $root $pidExpected $map $scope
    $after = @([BinderJetLeafMetadata]::CollectScoped($root, $scope, $pidExpected))
    if ((ScopedInventorySignature $records) -cne (ScopedInventorySignature $after)) { throw 'The Sequence inventory changed during field reads.' }
    AssertScopeProof $root $pidExpected $handles
    $afterMachine = NativeMachine $root $pidExpected $handles
    if ($afterMachine -cne $machine) { $script:identityFailure = $true; throw 'The selected machine identity changed during recovery.' }
    AssertAutomatic $root $pidExpected $handles
    $script:controlWait = $true
    $state = ([BinderJetNativeProcess]::ReadText($root, (HandleOf $handles 'state'), $pidExpected, $nativeWaitPolicy)).Trim()
    if ($state -notin @('AUTO','RUNNING')) { throw 'Automatic recipe updates require a fresh AUTO/RUNNING state.' }
    return @{success=$true;machine=$machine;fields=$fields;field_map=$map;handles=$handles;setting=$fields['textBoxHeatingOutput'];state=$state}
}

function PreparedControl($root, $pidExpected, $records) {
    $script:controlWait = $true
    if ($records.Count -eq 0 -or $records.Count -gt 900) { throw 'A bounded native leaf metadata snapshot is required.' }
    $irRecord = UniqueVisibleRecord $records 'textBoxHeatingOutput' $true
    $saveRecord = UniqueVisibleRecord $records 'btnSave' $true
    $ir = [IntPtr][long]$irRecord.hwnd; $save = [IntPtr][long]$saveRecord.hwnd
    $scope = [BinderJetLeafMetadata]::CommonAncestor($root, $ir, $save, $pidExpected)
    if ($scope -eq $root) { throw 'IR and Save do not belong to an isolated Sequence view.' }
    $map = @{}
    foreach ($record in $records) {
        if (-not $record.visible) { continue }
        $window = [IntPtr][long]$record.hwnd
        if (-not [BinderJetLeafMetadata]::IsDescendant($root, $scope, $window, $pidExpected)) { continue }
        $kind = [BinderJetNativeFields]::Kind($root, $window, $pidExpected)
        if ($kind -notin @('text','toggle')) { continue }
        $id = [string]$record.id
        if ([string]::IsNullOrWhiteSpace($id) -or $map.ContainsKey($id)) { throw 'A visible Sequence input has a blank or duplicate AutomationId.' }
        $map[$id] = @{hwnd=$window.ToInt64();kind=$kind}
    }
    if (-not $map.ContainsKey('textBoxHeatingOutput')) { throw 'The native Sequence IR field is missing.' }
    [BinderJetNativeFields]::ValidateSave($root, $save, $pidExpected)
    $fields = ReadFields $root $pidExpected $map $scope
    $newHandles = @{scope=$scope.ToInt64();save=$save.ToInt64();ir=$ir.ToInt64()}
    foreach ($pair in @(@('machine','labelMachineName'),@('state','labelTaskStatus'),@('sequences','btnSequences'))) {
        $record = UniqueVisibleRecord $records $pair[1] $true
        if ($null -ne $record) { $newHandles[$pair[0]] = [long]$record.hwnd }
    }
    $verifiedMachine = NativeMachine $root $pidExpected $newHandles
    if ($verifiedMachine -cnotin $machineCaptions -or ($request.machine -and $verifiedMachine -cne [string]$request.machine)) {
        if ($verifiedMachine -cin $machineCaptions) { $script:identityFailure = $true }
        throw 'Control requires an exact native machine label matching the selected machine.'
    }
    $newHandles['scope_proof'] = ScopeProof $root $pidExpected $newHandles
    return @{success=$true;machine=$verifiedMachine;fields=$fields;field_map=$map;handles=$newHandles;setting=$fields['textBoxHeatingOutput']}
}

$script:identityFailure = $false
$script:controlWait = $false

try {
    $json = if ($PSBoundParameters.ContainsKey('RequestJson')) { $RequestJson } else { [Console]::In.ReadToEnd() }
    $request = $json | ConvertFrom-Json
    ImportBundledBridge ([string]$request.bridge_path)
    $nativeWaitPolicy = [BinderJetWaitPolicy]::Bounded
    if ($request.operation -eq 'discover') {
        $hasImageFilter = -not [string]::IsNullOrWhiteSpace([string]$request.expected_image_path)
        if ($request.expected_machine -ceq 'M2' -and -not $hasImageFilter) {
            throw 'M2 reconnect requires the selected controller executable path.'
        }
        if ($hasImageFilter -and $request.expected_machine -cin $machineCaptions) {
            $nativeWaitPolicy = [BinderJetWaitPolicy]::WaitForResponse
        }
        $windows = New-Object 'Collections.Generic.List[object]'
        $complete=$true; $visited=0
        $instance = $null
        try {
            $registry = [IO.Path]::Combine([Environment]::GetFolderPath('LocalApplicationData'), 'BinderJet.Unified', 'runtime-instance.json')
            $info = New-Object IO.FileInfo($registry)
            if ($info.Exists -and $info.Length -le 65536) { $instance = [IO.File]::ReadAllText($registry) | ConvertFrom-Json }
        } catch { }
        foreach ($process in (Get-Process)) {
            if (++$visited -gt 4096) { $complete=$false;break }
            $title = [string]$process.MainWindowTitle; $name = [string]$process.ProcessName
            if ($title -eq 'BinderJet Unified Launcher') { continue }
            if (($title + ' ' + $name) -notmatch '(?i)Binder\s*Jet|BinderJet|BinderjetController') { continue }
            $image = ''; try { $image = [string]$process.Path } catch { }
            if ($request.expected_image_path -and [string]::IsNullOrWhiteSpace($image)) { $complete=$false;continue }
            if ($request.expected_image_path -and -not [string]::Equals($image,[string]$request.expected_image_path,[StringComparison]::OrdinalIgnoreCase)) { continue }
            $window = $process.MainWindowHandle
            if ($window -eq [IntPtr]::Zero) { $window = [BinderJetNativeProcess]::FindRoot([int]$process.Id) }
            if ($window -eq [IntPtr]::Zero) { continue }
            $machine = 'unknown'
            if ([BinderJetQueuedNavigation]::Responsive($window,[int]$process.Id,100,$nativeWaitPolicy)) {
                try { $machine = DiscoverNativeMachine $window ([int]$process.Id) ($request.expected_machine -ceq 'M2') } catch { }
            }
            # Only a native label proves the reconnect partition or identifies M2.
            if (-not $request.expected_machine -and $machine -ceq 'unknown') {
                if ($null -ne $instance -and [int]$instance.processId -eq $process.Id -and [string]$instance.machineName -in @('M1','S3')) {
                    $machine = [string]$instance.machineName
                } else {
                    $machine = MachineKind ($title + ' ' + [IO.Path]::GetFileName($image))
                }
            }
            if ($request.expected_machine -and $machine -eq 'unknown') { $complete=$false }
            if ($request.expected_machine -and $machine -ne [string]$request.expected_machine) { continue }
            if ($windows.Count -ge 12) { $complete=$false;break }
            $windows.Add(@{machine=$machine;pid=$process.Id;hwnd=$window.ToInt64();title=$title;image_path=$image})
        }
        $response = @{success=$true;windows=@($windows.ToArray());complete=$complete}
    } else {
        $readOnly = $request.operation -in @('validate','read_status')
        $isM2 = $request.machine -ceq 'M2'
        if (-not $readOnly -and $request.machine -cnotin $machineCaptions) {
            throw 'Sequence operations require M1, M2 or S3.'
        }
        $root = [IntPtr][long]$request.hwnd; $pidExpected = [int]$request.pid; $handles = $request.handles
        # Validate ownership before any target window messages.
        $script:identityFailure = $true
        [BinderJetNativeProcess]::ValidateWindow($root, $pidExpected)
        $script:identityFailure = $false
        if ($isM2 -or ($request.machine -cin $machineCaptions -and -not [string]::IsNullOrWhiteSpace([string]$request.image_path))) {
            AssertControllerImage $pidExpected
            $nativeWaitPolicy = [BinderJetWaitPolicy]::WaitForResponse
        }
        $waitsForResponse = $nativeWaitPolicy -eq [BinderJetWaitPolicy]::WaitForResponse
        if ($request.operation -eq 'validate') {
            $handles = @{}
            if ($isM2) {
                $script:identityFailure = $true
                $label = VisibleMachineLabel $root $pidExpected @([BinderJetNativeProcess]::Enumerate($root, $pidExpected, $nativeWaitPolicy))
                if ($null -eq $label) { throw 'The exact M2 machine label could not be verified.' }
                $handles['machine'] = [long]$label.hwnd
            }
        }
        $requireExact = $isM2 -or -not $readOnly
        $machine = if ($request.operation -eq 'validate' -and -not $isM2) { [string]$request.machine } elseif ($request.operation -eq 'recover_control' -and $null -ne (ValueOf $handles 'scope_proof')) {
            # Validate exact cached global handles first; NativeMachine otherwise
            # allows visible-root discovery when a machine handle is missing.
            $script:controlWait = $true
            AssertGlobalProof $root $pidExpected $handles
            CheckMachine $root $pidExpected $handles $false
        } elseif ($request.operation -eq 'recover_control') {
            try { CheckMachine $root $pidExpected $handles $requireExact } catch {
                if ($script:identityFailure) { throw }
                CheckMachine $root $pidExpected @{} $requireExact
            }
        } else { CheckMachine $root $pidExpected $handles $requireExact }
        switch ([string]$request.operation) {
            'validate' {
                $response = @{success=$true;machine=$machine;handles=$handles}
            }
            'read_status' {
                $script:controlWait = $true
                $stateHandle = HandleOf $handles 'state'
                if ($stateHandle -eq [IntPtr]::Zero -and $request.bootstrap_status -eq $true -and
                    $null -eq (ValueOf $handles 'scope_proof')) {
                    # Rebound endpoints have no cached controls yet. Discover
                    # exact global labels read-only; do not enter any page.
                    $controls = @([BinderJetNativeProcess]::Enumerate($root, $pidExpected, $nativeWaitPolicy))
                    $captions = @()
                    if ($isM2) { $captions = $machineCaptions + $m2StatusCaptions }
                    $records = @(VisibleGlobalLabels $root $pidExpected $controls $captions)
                    $record=UniqueVisibleRecord $records 'labelTaskStatus' $true
                    $stateHandle=[IntPtr][long]$record.hwnd
                    $machineRecord=UniqueVisibleRecord $records 'labelMachineName' $true
                    $handles=@{state=$stateHandle.ToInt64();machine=[long]$machineRecord.hwnd}
                    $machine=CheckMachine $root $pidExpected $handles $requireExact
                }
                $script:controlWait = $true
                if (-not (Owned $root $stateHandle $pidExpected)) { throw 'The audited task-state label is unavailable.' }
                if ($isM2) { AssertLabelIdentity $root $pidExpected $stateHandle 'labelTaskStatus' }
                $state = ([BinderJetNativeProcess]::ReadText($root, $stateHandle, $pidExpected, $nativeWaitPolicy)).Trim()
                $response = @{success=$true;machine=$machine;state=$state;handles=$handles}
            }
            'enter_sequence' {
                # A native menu click creates/shows the existing Sequence view.
                # Never identify, read, scroll or open the Process table.
                try { ClickNavigation $root $pidExpected $handles 'btnSequences' } catch {
                    # Both checks precede dispatch. Let the existing reconnect path
                    # revalidate the target and job before a new preparation.
                    if ($isM2 -and $_.Exception.GetBaseException().Message -cin @(
                            'The audited visible navigation button is unavailable.',
                            'The audited navigation button is not visible and enabled.')) {
                        $script:controlWait = $true
                    }
                    throw
                }
                $response = @{success=$true;machine=$machine;entered=$true}
            }
            'metadata' {
                $response = @{success=$true;records=@(ReadSequenceInventory { SequenceMetadata $root $pidExpected } $waitsForResponse)}
            }
            'prepare_control' {
                $records = @($request.metadata | Where-Object { $null -ne $_ })
                if ($records.Count -eq 0) { $records = @($request.records | Where-Object { $null -ne $_ }) }
                $response = PreparedControl $root $pidExpected $records
            }
            'recover_control' {
                # A single read-only operation with no navigation, IR edit or Save.
                $script:controlWait = $true
                if (-not $waitsForResponse -and [BinderJetQueuedNavigation]::IsUserEditing($root, $pidExpected)) { throw 'The user is editing a target field; automatic Save is suspended.' }
                if ($null -ne (ValueOf $handles 'scope_proof')) {
                    # No general catch: provider, global identity and scoped inventory
                    # failures cannot fall back to a broader inventory.
                    AssertGlobalProof $root $pidExpected $handles
                    if (ScopeStructureMatches $root $pidExpected $handles) {
                        $response = ScopedPreparedControl $root $pidExpected $handles
                    } else {
                        $response = VisibleReaudit $root $pidExpected $handles
                    }
                } else {
                    $response = VisibleReaudit $root $pidExpected $handles
                }
            }
            'verify_control' {
                AssertAutomatic $root $pidExpected $handles
                AssertCsvFile $request.csv_token $request.observation
                $script:controlWait = $true
                $scope = HandleOf $handles 'scope'
                if (-not (Owned $root $scope $pidExpected)) { throw 'The audited Sequence view identity changed.' }
                $fields = ReadFields $root $pidExpected $request.field_map $scope
                $response = @{success=$true;fields=$fields;setting=$fields['textBoxHeatingOutput'];handles=$handles;field_map=$request.field_map}
            }
            'apply' {
                AssertAutomatic $root $pidExpected $handles
                $script:controlWait = $true
                $scope = HandleOf $handles 'scope'; $ir = HandleOf $handles 'ir'; $save = HandleOf $handles 'save'
                if (-not (Owned $root $scope $pidExpected)) { throw 'The controlled Sequence view identity changed.' }
                if (-not [BinderJetLeafMetadata]::IsDescendant($root, $scope, $ir, $pidExpected) -or
                    -not [BinderJetLeafMetadata]::IsDescendant($root, $scope, $save, $pidExpected)) { throw 'IR/Save no longer belong to the controlled Sequence view.' }
                $irMap = ValueOf $request.field_map 'textBoxHeatingOutput'
                if ($null -eq $irMap -or [long](ValueOf $irMap 'hwnd') -ne $ir.ToInt64() -or [string](ValueOf $irMap 'kind') -cne 'text') { throw 'The IR field map no longer matches its verified native handle.' }
                # A selected controller can wait for the state reply. Audit the fields after that wait.
                if ($waitsForResponse) {
                    [BinderJetNativeFields]::ValidateSave($root, $save, $pidExpected)
                    AssertAutomatic $root $pidExpected $handles
                    $script:controlWait = $true
                }
                $before = ReadFields $root $pidExpected $request.field_map $scope
                AssertOtherFields $before $request.baseline
                if (-not $before.ContainsKey('textBoxHeatingOutput') -or [string]$before['textBoxHeatingOutput'] -cne [string]$request.expected_ir) { throw 'The IR setting changed outside this module; no settings were saved.' }
                $script:controlWait = $false
                $desired = FiniteNumber ([string]$request.power)
                if ($desired -lt 0 -or $desired -gt 100) { throw 'IR recipe power must be in 0..100.' }
                if ($isM2 -and $desired -lt 0.3) {
                    $script:controlWait = $true
                    throw 'M2 automatic heating requires at least 0.3 percent IR power.'
                }
                if ([string]::IsNullOrWhiteSpace([string]$request.edit_marker) -or [string]::IsNullOrWhiteSpace([string]$request.save_marker)) { throw 'Write-ahead edit/Save markers are required.' }
                if (-not $waitsForResponse) {
                    $script:controlWait = $true
                    [BinderJetNativeFields]::ValidateSave($root, $save, $pidExpected)
                }
                AssertAutomatic $root $pidExpected $handles
                $script:controlWait = $false
                AssertCsvFile $request.csv_token $request.observation
                [IO.File]::WriteAllText([string]$request.edit_marker, 'edit-may-have-started')
                [BinderJetNativeFields]::SetIr($root, $ir, $pidExpected, [string]$request.power, $nativeWaitPolicy)
                if ($waitsForResponse) {
                    [BinderJetNativeFields]::ValidateSave($root, $save, $pidExpected)
                    AssertAutomatic $root $pidExpected $handles
                }
                $after = ReadFields $root $pidExpected $request.field_map $scope
                AssertOtherFields $after $request.baseline
                if ([Math]::Abs((FiniteNumber ([string]$after['textBoxHeatingOutput'])) - $desired) -gt 0.000000001) { throw 'IR input readback failed before Save.' }
                AssertAutomatic $root $pidExpected $handles
                # The controller may log more layers while the admitted edit is in flight.
                AssertCsvFile $request.csv_token $request.observation -AfterIrEdit
                if (-not $waitsForResponse) { [BinderJetNativeFields]::ValidateSave($root, $save, $pidExpected) }
                # This durable marker precedes the only Save. A timeout,
                # cancellation or uncertain result must never trigger a retry.
                [IO.File]::WriteAllText([string]$request.save_marker, 'save-may-have-started')
                if ([string]::IsNullOrWhiteSpace([string]$request.dispatch_receipt) -or
                    [string]::IsNullOrWhiteSpace([string]$request.transaction_id)) { throw 'A transaction receipt is required.' }
                $lifetime = [Diagnostics.Process]::GetProcessById($pidExpected).StartTime.ToUniversalTime().Ticks
                [BinderJetNativeFields]::SaveAndWait($root, $save, $pidExpected)
                if ([Diagnostics.Process]::GetProcessById($pidExpected).StartTime.ToUniversalTime().Ticks -ne $lifetime) { throw 'The Save process lifetime changed.' }
                $receipt = @{transaction_id=[string]$request.transaction_id; pid=$pidExpected;
                    hwnd=$root.ToInt64(); power=[string]$request.power; completed=$true}
                [IO.File]::WriteAllText([string]$request.dispatch_receipt, ($receipt | ConvertTo-Json -Compress))
                $verified = [BinderJetNativeFields]::Read($root, $ir, $pidExpected, 'text', $nativeWaitPolicy)
                if ([Math]::Abs((FiniteNumber $verified) - $desired) -gt 0.000000001) { throw 'IR readback after queued Save did not match.' }
                $response = @{success=$true;save_invoked=$true;setting=$verified}
            }
            default { throw 'Unsupported native helper operation.' }
        }
    }
    $response | ConvertTo-Json -Depth 10 -Compress
} catch {
    $kind = if ($script:identityFailure) { 'identity' } elseif ($script:deadlineWait) { 'deadline_wait' } elseif ($script:observationWait) { 'observation_wait' } elseif ($script:controlWait) { 'control_wait' } else { 'operation' }
    @{success=$false;error=$_.Exception.Message;error_kind=$kind} | ConvertTo-Json -Depth 3 -Compress
    exit 1
}
