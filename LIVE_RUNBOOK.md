$enc=[System.Text.UTF8Encoding]::new($false)
$docs = Join-Path (Get-Location) "docs"
if (-not (Test-Path $docs)) { New-Item -ItemType Directory -Path $docs | Out-Null }

$runbook = Join-Path $docs "LIVE_RUNBOOK.md"
$body = @'
# C9: Live Runbook (Human Steps)

**This runbook requires an OpenRouter API key with credit.** The agent (Qwen) prepared these commands; Medo runs them.

## Prerequisites

1. Get an OpenRouter API key from https://openrouter.ai/keys
2. Set it in your environment:
   ```powershell
   $env:OPENROUTER_API_KEY = "sk-or-..."