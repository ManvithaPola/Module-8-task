# Reproduce every result in ./results (Windows PowerShell).  Usage:  powershell -ExecutionPolicy Bypass -File .\run_all.ps1
# No pip installs are needed (Python 3.10+; tested on 3.13). Everything runs offline with the documented stand-ins.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$code = Join-Path $root "code_examples"
$res  = Join-Path $root "results"
New-Item -ItemType Directory -Force $res | Out-Null
$env:PYTHONIOENCODING = "utf-8"
Set-Location $code

function Run($cmd, $outfile) {
    Write-Host ">> python $cmd"
    cmd /c "python $cmd > `"$res\$outfile`" 2>&1"
    if ($LASTEXITCODE -ne 0) { Write-Host "   FAILED (exit $LASTEXITCODE) - see results\$outfile"; exit 1 }
}

# 0. data validation + unit tests
Run "validate_data.py"                                   "00_validate_data.txt"
Run "-m unittest -v test_module8"                        "00_unit_tests.txt"

# Part A - experiments A1-A4 (writes A1_chunking.txt, A2_retriever.txt, A3_topk.txt, A4_*.txt, A5_*.txt, A_summary.json)
Run "rag_experiments.py"                                 "A_all_experiments_console.txt"

# Part B - B1-B3 security demos, B4 threshold, B6 failures, B5 groundedness, final comparison
Run "part_b_grounding.py --step all"                     "B_all_steps_console.txt"

# Demos of the individual scripts (final configuration) + the original starter pipeline for comparison
Run "05_rag_eval.py --no-llm"                            "05_rag_eval_final_config.txt"
Run "05_rag_eval.py --no-llm --config starter"           "05_rag_eval_starter_config.txt"
Run "04_end_to_end_rag.py --no-llm --show-prompt `"Is shipping free for 1200 rupees?`"" "04_show_prompt_shipping.txt"
Run "04_end_to_end_rag.py --no-llm `"Do you deliver to Nepal?`""                        "04_abstention_nepal.txt"
Run "04_end_to_end_rag.py --no-llm --role hr `"How many days of annual leave do employees get?`"" "04_role_hr.txt"
Run "04_end_to_end_rag.py --no-llm `"How many days of annual leave do employees get?`""           "04_role_customer_blocked.txt"

# Part C - graph (writes C*.txt/.md into results via --save) + full console runs for three roles
Run "06_knowledge_graph_rag.py --save"                   "C_full_run_support_agent.txt"
Run "06_knowledge_graph_rag.py --role customer"          "C_full_run_customer.txt"
Run "06_knowledge_graph_rag.py --role operations"        "C_full_run_operations.txt"

Write-Host "`nDone. Results are in $res"
