param([switch]$CheckOnly)
$ErrorActionPreference = 'Stop'
$root = (rustc --print sysroot)
$linker = Join-Path $root 'lib/rustlib/x86_64-pc-windows-msvc/bin/rust-lld.exe'
$target = Join-Path $PSScriptRoot '../sources/sem_grid.dll'
$source = Join-Path $PSScriptRoot 'sem_grid.rs'
# Fail before producing a new DLL if a leaf export acquires a call,
# panic branch or spin instruction. This check is specific to rustc x64 assembly.
$flags = @('--edition','2021','--crate-type','cdylib','--target','x86_64-pc-windows-msvc',
           '-C','panic=abort','-C','opt-level=3','-C','debuginfo=0')
$listing = [System.IO.Path]::GetTempFileName()
try {
    & rustc @flags --emit=asm -o $listing $source
    if ($LASTEXITCODE) {throw 'SEM assembly check failed'}
    $asm = Get-Content -Raw -LiteralPath $listing
} finally {
    Remove-Item -LiteralPath $listing -ErrorAction SilentlyContinue
}
foreach ($export in @('sem_otsu256','sem_grid_abi','sem_nlm5','sem_render','sem_render6','sem_sobel','sem_site_groups','sem_gather','sem_crossings','sem_compact','sem_gauss5','sem_has_fma')) {
    $match = [regex]::Match($asm, "(?ms)^$($export):\s*(.*?)(?=^\s*\.(?:seh_endproc|section|def|globl)\b|\z)")
    $body = $match.Groups[1].Value
    if (!$match.Success -or $body -notmatch '\bretq?\b' -or
        $body -match '(?im)\b(callq?|pause|ud2)\b|panic|rust_begin_unwind|^\s*j\w+\s+(?!\.L)') {
        throw "Review generated code for $export before building the DLL."
    }
}
Write-Output 'SEM leaf export checks passed'
if ($CheckOnly) {return}
& rustc @flags -C "linker=$linker" -C linker-flavor=lld-link -C "link-args=/DEBUG:NONE /NOENTRY /NODEFAULTLIB /NOIMPLIB /TIMESTAMP:0" -o $target $source
if ($LASTEXITCODE) {throw 'SEM build failed'}
Get-FileHash -LiteralPath $target -Algorithm SHA256
# Update the pinned SHA-256 in sources/semkit/kernel.py after a rebuild.


