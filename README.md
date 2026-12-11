# Campus Placement AI
Windows / Python 3.11. Extract ZIP, open this folder in VS Code, open PowerShell terminal:

```
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```
No activation required. Open http://localhost:8501 if browser does not open. Initial training starts automatically. Public Qwen model downloads on first AI question (internet required; no paid API or token normally required). Disable LLM checkbox to use keyword fallback. CPU inference can be slow. Keep app local; no authentication is implemented.

Daily uploads: CSV/XLSX, student_id required. New students need all 15 input fields; existing students may upload partial changes. Blank cells preserve old values; explicitly use Pending to reset actual outcome. 0 means final not placed, 1 means placed. Salary must be zero/blank for unplaced/pending. Optional student_name supports name search. Uploads run validation, SQL upsert, retraining decision and report refresh immediately. Invalid rows are rejected and downloadable. Reports are JSON/CSV. Model retrains after 25 net new labelled records or seven days since training with changed labelled data, checked on upload. No background server or scheduled job needed. Predictions are separate from actual outcomes. Repeated uploads can create repeated history snapshots, not duplicate students. Runtime files persist in runtime/. Back up that folder. To reset, stop app and rename runtime folder.

The LangGraph workflow uses deterministic tool nodes and conditional routing; the LLM selects from restricted analytics tools, not arbitrary SQL. This is a prototype, not an autonomous general-purpose agent. Supported question types are listed in assistant.py; complex questions may require reformulation. Student IDs in the original S-number format and optional names are searchable. No external validation of dataset provenance or salary units; original data is preserved. Scores are not calibrated probabilities and must not determine student eligibility. Holdout is fixed by student ID, with internal validation for selection; repeated monitoring is not an independent external test. The original data includes resume scores above 100; validation allows up to 200 pending confirmation. New branches are accepted but model generalization is unverified. No fabricated metrics.

## Daily entry options
Open Daily upload. Choose Single student form, Excel-style table, or CSV / Excel file. Save once to trigger the same LangGraph workflow. Excel and CSV templates are available. Initial student names are fictional. New students need all feature fields; existing IDs support partial updates. No background service runs while the application is closed.
