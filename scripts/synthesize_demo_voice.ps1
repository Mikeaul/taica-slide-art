param(
    [Parameter(Mandatory=$true)][string]$TextPath,
    [Parameter(Mandatory=$true)][string]$OutputPath
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime] | Out-Null
[Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime] | Out-Null

$speaker = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | Where-Object { $_.DisplayName -eq 'Microsoft Yating' } | Select-Object -First 1
if (-not $voice) { throw 'Traditional Chinese Windows voice is not installed.' }
$speaker.Voice = $voice
$text = [System.IO.File]::ReadAllText((Resolve-Path -LiteralPath $TextPath).Path, [System.Text.Encoding]::UTF8)
$operation = $speaker.SynthesizeTextToStreamAsync($text)
$method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and
    $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
if (-not $method) { throw 'Cannot find the WinRT async operation adapter.' }
$task = $method.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null, @($operation))
$task.Wait()
$speechStream = $task.Result
$readStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($speechStream)
$output = [System.IO.File]::Create([System.IO.Path]::GetFullPath($OutputPath))
try { $readStream.CopyTo($output) } finally { $output.Dispose(); $readStream.Dispose(); $speechStream.Dispose(); $speaker.Dispose() }
Write-Output "Saved local speech audio."
