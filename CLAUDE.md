# Project Environment & Execution Rules

## Conda Environment Enforcement
- **Environment Name**: `papagaio`
- ALL commands (installations, scripts, tests) MUST run inside the `papagaio` Conda environment.
- NEVER execute `pip install` or `python` directly on the global/system environment.

## Execution Standards:
- **Installing packages**: Always use `conda run -n papagaio pip install <package>` or `conda install -n papagaio <package>`.
- **Running Python scripts**: Always use `conda run -n papagaio python <script>` or ensure the subshell runs within `papagaio`.
- **Running tests**: Use `conda run -n papagaio pytest`.
- **Python Binary Location**: Use `$(conda info --base)/envs/papagaio/bin/python` when an explicit interpreter path is required.
