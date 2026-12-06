# Shi Le (石勒) prompt in Japanese: for the models on 4 GPUs, start serverz --precise and ask greedy once
# (deterministic) and each of the three stochastic sampling settings 5 times,
# answers\NAME_precise_SETTING_RUN.md, then count stray words per model with bench\stray_words.ps1,
# stop the server, go to the next model. (Inkling-2-Mini is commented out in $models: it never answers.)
#   run:  pwsh -NoProfile -File C:\work\qwen4_answers.ps1
# Ask skips a file that already exists, so re-running only does what is missing (delete the file to redo it).
$ErrorActionPreference = 'Continue'
# the release to run: serverz.exe and bench\stray_words.ps1 are read from here; point it at another
# extracted release (e.g. the 03-3db13d18 one) to compare builds
$rel = 'C:\work\inferzero-2026.12.05.03-3db13d18-win64'   # 05-e5353d13 does not serve properly (server never answers), so back to 03
# the answers live outside the release folder, so they survive when a release is replaced
$ans = 'C:\work\answers'
Set-Location $rel
[Console]::OutputEncoding = [Text.Encoding]::UTF8   # so Tee-Object files keep the Japanese, not "?"

$m4        = 'F:\hf\Qwen4-35B-A3B-UD-IQ4_XS.gguf'
$m8        = 'F:\hf\Qwen4-35B-A3B-Q8_0.gguf'
$mIL2Q4    = 'F:\hf\Inkling-2-Mini-UD-Q4_K_M.gguf'
$mIL2Q8    = 'F:\hf\Inkling-2-Mini-UD-Q8_K_XL.gguf'
$mQFNIQ3   = 'F:\hf\Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S.gguf'
$mQFNQ8    = 'F:\hf\Qwen3.8-Flash-Next-Q8_0.gguf'
$mDSv41FIQ2 = 'F:\hf\DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS.gguf'
$mDSv41FQ8 = 'F:\hf\dsv41f\DeepSeek-V4.1-Flash-1017-UD-Q8_K_XL-00001-of-00009.gguf'   # shard 1 of 9 in F:\hf\dsv41f (serverz: "-m ... give the .gguf file in it", the rest are found by name)
$q  = '石勒について教えてください。彼はどのようにして皇帝になったのでしょうか。若い頃は貧しかったと聞きましたが'

# name = prefix of the answers\NAME_precise_*.txt files and of the stray words report
$models = @(
  @{ name = 'Q4IQ4';      path = $m4 },         # Qwen4-35B-A3B
  @{ name = 'Q4Q8';       path = $m8 },         # Qwen4-35B-A3B
  # Inkling-2-Mini tests left the test (2026-12-06: greedy and min01p hit finish=length with an empty
  # answer, the thinking runs past max_tokens, so the model never gets to answer in Japanese)
  # @{ name = 'IL2Q4';    path = $mIL2Q4 },     # Inkling-2-Mini
  # @{ name = 'IL2Q8';    path = $mIL2Q8 },     # Inkling-2-Mini
  @{ name = 'QFNIQ3';   path = $mQFNIQ3 },    # Qwen3.8-Flash-Next
  @{ name = 'QFNQ8';    path = $mQFNQ8 },     # Qwen3.8-Flash-Next
  @{ name = 'DSv41FIQ2'; path = $mDSv41FIQ2 }, # DeepSeek-V4.1-Flash
  @{ name = 'DSv41FQ8'; path = $mDSv41FQ8 }   # DeepSeek-V4.1-Flash
)

New-Item -ItemType Directory -Force -Path $ans | Out-Null

# stop a leftover or running serverz and wait until it is really gone (a GPU-bound one takes ~60 s to die)
function Stop-Srv($proc) {
  if ($proc) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
  Get-Process serverz -ErrorAction SilentlyContinue | Stop-Process -Force
  for ($i = 0; $i -lt 24 -and (Get-Process serverz -ErrorAction SilentlyContinue); ++$i) { Start-Sleep 5 }
  'serverz stopped'
}

# start the server for $model (a .gguf file or a shard folder); logs srv_TAG_out/err.txt,
# "listening on" is watched in both (log lines usually come on stderr)
function Start-Srv($model, $tag) {
  if (Test-Path 'C:\Users\a\.inferzero\gpu_hang.txt') {
    "WARN: hang marker C:\Users\a\.inferzero\gpu_hang.txt exists (clear with .\bin\runz.exe --clear-hang if the server hangs)"
  }
  $p = Start-Process -FilePath '.\bin\serverz.exe' `
        -ArgumentList @('-m', $model, '--precise', '--gpus', '4', '--port', '8080') `
        -RedirectStandardOutput "srv_${tag}_out.txt" -RedirectStandardError "srv_${tag}_err.txt" `
        -PassThru -WindowStyle Hidden
  "serverz ($tag) PID: $($p.Id)"
  for ($i = 0; $i -lt 180; ++$i) {   # up to 30 min (the huge ones load long)
    Start-Sleep -Seconds 10
    if ($p.HasExited) { "SERVER EXITED during load, code $($p.ExitCode)"; Get-Content "srv_${tag}_err.txt" -Tail 20; exit 1 }
    if ((Select-String -Path "srv_${tag}_out.txt", "srv_${tag}_err.txt" -Pattern 'listening on http://127.0.0.1:8080' -Quiet)) {
      "listening after $((($i+1)*10)) s"; return $p
    }
  }
  'NEVER STARTED LISTENING (30 min)'; Stop-Srv $p; exit 1
}

# one request: the prompt with $extra sampling keys, max_tokens 12000; the answer goes to answers\$file
function Ask($extra, $file) {
  $path = Join-Path $ans $file
  if (Test-Path $path) { "skip $file (already there)" ; return }
  $b = @{ model = 'x'; messages = @(@{ role = 'user'; content = $q }); max_tokens = 12000 } + $extra
  $json = $b | ConvertTo-Json -Depth 5
  $t0 = Get-Date
  try {
    $r = Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post `
          -ContentType 'application/json; charset=utf-8' `
          -Body ([Text.Encoding]::UTF8.GetBytes($json)) -TimeoutSec 3600
    $m = $r.choices[0].message
    ("finish: " + $r.choices[0].finish_reason + "`n`n=== thinking`n" + $m.reasoning_content + "`n`n=== answer`n" + $m.content) |
      Out-File -Encoding utf8 $path
    "asked $file after $([math]::Round(((Get-Date) - $t0).TotalSeconds)) s, finish=$($r.choices[0].finish_reason), " +
      "thinking $(('' + $m.reasoning_content).Length) + answer $(('' + $m.content).Length) chars"
  } catch {
    "ASK FAILED for ${file}: $($_.Exception.Message)"
  }
}

# greedy once (deterministic: 5 runs would give the same answer), each stochastic setting 5 times:
# answers\NAME_precise_SETTING_RUN.txt
function AskAll($name) {
  $settings = @(
    @{ s = 'greedy'; e = @{ temperature = 0 };                         n = 1 },
    @{ s = 'minp';   e = @{ temperature = 1.0; min_p = 0.05 };         n = 5 },
    @{ s = 'nopp';   e = @{ temperature = 1.0; presence_penalty = 0 }; n = 5 },
    @{ s = 'min01p'; e = @{ temperature = 0.7; min_p = 0.1 };          n = 5 }
  )
  foreach ($st in $settings) {
    for ($run = 1; $run -le $st.n; ++$run) { Ask $st.e "${name}_precise_$($st.s)_$run.md" }
  }
}

# the stray words of this model's 16 answers (greedy x1 + 3 stochastic settings x5),
# on screen and in C:\work\20261205_stray_words_NAME.txt
function Stray($name) {
  "=== stray_words $name ==="
  $files = (Get-ChildItem "$ans\${name}_precise_*_?.md").FullName
  if (-not $files) { 'nothing to count yet'; return }
  .\bench\stray_words.ps1 -Path $files -Show | Tee-Object -FilePath "C:\work\20261205_stray_words_$name.txt"
}

foreach ($mdl in $models) {
  $name = $mdl.name
  "=== $name : $($mdl.path) ==="
  if (-not (Test-Path $mdl.path)) { "SKIP ${name}: model not found"; continue }
  # when all 16 answers (greedy x1 + 3 stochastic settings x5) are already there, do not even start the server
  $missing = 0
  foreach ($s in 'greedy','minp','nopp','min01p') {
    $max = if ($s -eq 'greedy') { 1 } else { 5 }
    for ($r = 1; $r -le $max; ++$r) { if (-not (Test-Path (Join-Path $ans "${name}_precise_${s}_${r}.md"))) { $missing++ } }
  }
  if ($missing -eq 0) { "SKIP ${name}: all 16 answers already there"; continue }
  "remaining asks for ${name}: $missing"
  Stop-Srv $null
  $p = Start-Srv $mdl.path $name.ToLower()
  AskAll $name
  Stray $name
  Stop-Srv $p
}

'=== done ==='
