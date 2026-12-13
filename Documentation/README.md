# Truth Guardian — VERITY V12

**Challenge 4: AI Hallucination Detection & Reliability Assessment**

Truth Guardian evaluates AI-generated answers against retrieved or supplied evidence, identifies unsupported claims and contradictions, and reports reliability and hallucination risk.

## 1. Requirements

- 64-bit Python 3.10–3.14 (Python 3.10 recommended for Windows).
- A modern web browser.
- Internet access for the initial dependency installation and optional model downloads.
- Sufficient disk space for the selected optional models.

Extract the complete project archive into a writable directory. Keep the original folder structure intact.

## 2. Run on Windows

1. Open the extracted project directory.
2. Double-click `START_WINDOWS.bat`.
3. Wait while the launcher prepares the virtual environment and checks or installs the required Python packages.
4. In the setup checklist, select `8` to install both optional semantic models (recommended for multilingual evidence verification). Select `3` if you also want the built-in local Qwen reviewer.
5. Select `0` or press Enter to launch the application.
6. Open the local URL displayed in the terminal (normally `http://127.0.0.1:7890`). Keep the terminal open while using the application.

## 3. Run on Linux or macOS

Open a terminal in the extracted project directory and run the appropriate command:

```bash
# Linux
bash start_linux.sh

# macOS
bash start_macos.sh
```

Python must already be installed with virtual environment support. The launcher prepares the environment and installs missing core dependencies. To open the optional model setup checklist, append `--models` to the appropriate command. Use platform-compatible dependencies and local model runtimes.

Open the local URL printed by the server.

## 4. Evaluate an answer

1. Open the application and select a document-based demo or supply your own question, answer and evidence.
2. Select **Analyze** to evaluate the answer.
3. Inspect the verdict, highlighted claims, cited evidence and available confidence and risk estimates.
4. If the verdict is **REVIEW REQUIRED**, select **Investigate More** to request additional verification. Additional review depends on the configured reviewers and available evidence.
5. Export the JSON report if an evaluation record is needed.

The included response-level screening model runs locally on CPU. Optional NLI and embedding models support semantic evidence verification. Local Qwen, Ollama and OpenRouter are optional reviewer configurations. Online retrieval and cloud reviewers require network access and explicit consent; cloud reviewers also require appropriate credentials.

## 5. Troubleshooting

- Do not open `frontend/index.html` directly; the backend service must be running.
- If Windows dependency installation fails, inspect `logs/pip_install.txt` or run `REPAIR_ONLY_WINDOWS.bat`.
- On Linux or macOS, inspect `logs/pip_install_linux.txt` if dependency installation fails.
- Use checklist option `7` to run AI inference diagnostics.
- For an offline demonstration, install the desired optional models in advance and verify their availability.
- Stop the server with Ctrl+C in the terminal when finished.

## 6. Documentation

The scientific documentation in `Documentation/` describes the research methodology, model development, evaluation results and application workflow.
