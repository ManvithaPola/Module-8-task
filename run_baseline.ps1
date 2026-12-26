# Re-creates the BASELINE outputs (results/A1_baseline_*.txt) from the UNMODIFIED starter code kept in ./baseline_starter.
#   1) starter code on the starter's own 8 documents / 10 questions
#   2) starter code on the EXPANDED corpus + 30-question eval set (the fair baseline for Part A)
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_baseline.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$res  = Join-Path $root "results"
$env:PYTHONIOENCODING = "utf-8"
New-Item -ItemType Directory -Force $res | Out-Null

function Run($dir, $cmd, $outfile) {
    Push-Location $dir
    cmd /c "python $cmd > `"$res\$outfile`" 2>&1"
    Pop-Location
    Write-Host "python $cmd -> results\$outfile"
}

$orig = Join-Path $root "baseline_starter"
Run $orig "05_rag_eval.py --no-llm"                                  "A1_baseline_05_rag_eval_original10q.txt"
Run $orig "03_retrieval_strategies.py"                               "A1_baseline_03_retrieval_strategies_original.txt"
Run $orig "04_end_to_end_rag.py --no-llm --show-prompt `"Is shipping free for 1200 rupees?`"" "A1_baseline_04_end_to_end_original.txt"
Run $orig "06_knowledge_graph_rag.py"                                "A1_baseline_06_graph_original.txt"
Run $orig "06_knowledge_graph_rag.py --role customer"                "A1_baseline_06_graph_original_role_customer.txt"
Run $orig "01_revision_chunking_embeddings.py"                       "A1_baseline_01_original.txt"
Run $orig "02_why_rag.py"                                            "A1_baseline_02_original.txt"

# starter code, expanded data
$tmp = Join-Path $env:TEMP "module8_baseline_expanded"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
Copy-Item $orig $tmp -Recurse
Remove-Item (Join-Path $tmp "data") -Recurse -Force
Copy-Item (Join-Path $root "code_examples\data") (Join-Path $tmp "data") -Recurse
Run $tmp "05_rag_eval.py --no-llm" "A1_baseline_05_rag_eval_expanded_data_original_code.txt"
Remove-Item $tmp -Recurse -Force
