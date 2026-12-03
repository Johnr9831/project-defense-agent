# Project Defense Preparation Assistant

A local CLI with three routes: script review, version comparison, and mock defense. It uses Gemma 3 4B through Ollama, although the `--model` option allows switching to another local open-weight model.

## 1. Installation and Execution on Windows

With Python 3.11 or 3.12 and Ollama installed, open PowerShell inside the extracted folder and run:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull gemma3:4b
.\.venv\Scripts\python.exe -m src.app --demo
```

If Python cannot connect to Ollama, open the Ollama application and run the last command again.

If Ollama interrupts generation due to repetition, the message indicates whether it occurred in `router`, `review`, `compare`, `mock_defense`, or `repair`. Check the installed version with `ollama --version` and first test a short response with:

```powershell
ollama run gemma3:4b "Respond only with OK"
```

The agent uses a JSON schema for generation, a maximum of 768 tokens, and a repetition penalty of 1.15. To ensure a fair comparison between experiments, keep these settings unchanged across all runs.

## 2. Single-Session Demo

Enter the following commands and requests in the same terminal:

1. Review the script and compare the test results against the report.
2. `/demo-v2`
3. Compare the versions and tell me what I corrected and what is still pending.
4. Ask me a defense question about the fifth test.
5. `/salir`

To use your own files, run the program with `--informe` and `--guion`. It also supports `--rubrica` and `--diapositivas`.

Supported file formats are UTF-8 TXT files and PDFs with selectable text. To load a revised version, use:

```text
/version "path/to/new_script.txt"
```

## 3. Recommended Order for Reading and Modifying the Code

| Order | Path | Content |
|---|---|---|
| 1 | `data/demo/` | Synthetic documents containing test versions. |
| 2 | `src/tools.py` | File reading, TF-IDF retrieval, and literal citation validation. |
| 3 | `src/prompts.py` | Route-specific prompt templates and router variants. |
| 4 | `src/chains.py` | Pydantic schemas, models, LCEL, and parallel branches. |
| 5 | `src/graph.py` | State management, router, RAG, retry mechanism, and session memory. |
| 6 | `src/app.py` | Command-line interface. |
| 7 | `eval/` | The 15 test cases, E1–E3 execution, and controlled graph testing. |
| 8 | `report/` | Guidelines for completing the paper and the initial AI usage log. |

The RAG mechanism retrieves local text passages before generation. The verifier ensures that each finding cites text from these passages. After one retry, the agent discards findings that remain invalid.

Literal citation validation verifies the source of the evidence. The relationship between the citation and the finding is evaluated manually.

The memory mechanism preserves conversation history while the program remains open. Each route restricts its permitted output types, and the verifier rejects findings belonging to another route before retrying.

During version comparison, the model selects passage IDs from each version, and Python inserts the literal text. Follow-up questions receive the unresolved issue from the previous comparison, even if that comparison ended without any findings.

Short projects provide the best initial testing conditions. TF-IDF retrieval relies on term matching, and the limit on retrieved passages per document may cause some content to be excluded.

## 4. Evaluation

```powershell
.\.venv\Scripts\python.exe -m eval.smoke_test
.\.venv\Scripts\python.exe -m eval.experiments e1
.\.venv\Scripts\python.exe -m eval.experiments e2
.\.venv\Scripts\python.exe -m eval.experiments e3
```

The controlled test uses simulated outputs to verify routing, memory, and the invalid citation scenario.

E1–E3 make real calls to Ollama and save CSV and JSON files in `eval/results/`. Add `--case REV01` to any experiment to initially test a single request. Use a different output directory with `--out` if you need to preserve a previous run.

- **E1:** Compares three router configurations across three repetitions. Records accuracy, consistency, and latency.

- **E2:** Compares zero-shot, few-shot, and Chain-of-Thought (CoT) prompting using the same model and parameters. Records accuracy and latency.

- **E3:** Compares a simple chain and the graph-based architecture using the same documents and requests. Records latency and the number of model calls for each complete test case, including preparation turns. Set `manual_success` to 1 if the output meets the evaluation criterion and cites relevant evidence, or 0 if it fails. Add the reason in `manual_notes`. The success rate is calculated by dividing the total number of successful cases by 15 for each architecture.

Refer to `report/README.md` for the organization of the paper.

To document the controlled execution trace in PowerShell, run:

```powershell
.\.venv\Scripts\python.exe -m eval.smoke_test | Tee-Object -FilePath .\report\debug_trace.txt
```
