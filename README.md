# HR Policy AI Assistant

A Gemini-only HR policy question-answering application. The standalone
ingestion command processes the policy PDF and stores chunks in local
persistent ChromaDB. The Streamlit application retrieves relevant chunks,
then uses Gemini to answer policy questions. Conversation history stays in
the current Streamlit session.

## About the project

This project was completed as part of the **Professional Certificate Program in Generative AI, Machine Learning, and Intelligent Automation** by Technology Innovation Hub of IIT Delhi, powered by Simplilearn.

## Requirements

- Python 3.14
- A Gemini API key
- Permission to use the HR policy PDF with this application
- The existing local ChromaDB database at `data/chroma_db`

## Local setup

From PowerShell in the project directory, create a virtual environment and
install the pinned dependencies:

```powershell
py -3.14 --version
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy the example configuration and edit `.env`:

```powershell
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` to your own key. The approved model settings are:

```dotenv
LLM_PROVIDER=gemini
CHAT_MODEL=gemini-3.6-flash
EMBEDDING_PROVIDER=gemini
EMBEDDING_MODEL=gemini-embedding-001
```

The local application reads configuration from process environment
variables and the local `.env` file. Streamlit Secrets are not used by the
final local deployment approach.

## Add and index the policy PDF

Place the approved source document at:

```text
data/the_nestle_hr_policy_pdf_2012.pdf
```

Confirm that the document may be used for this purpose. Keep the PDF,
extracted/generated policy data, and local ChromaDB files private; the
project's `.gitignore` excludes the `data` directory. Do not copy confidential
policy text into issues, logs, screenshots, or shared test output.

Run ingestion separately from the chat application:

```powershell
.\.venv\Scripts\python.exe ingest.py
```

Ingestion writes to `data/chroma_db`, collection `hr_policy_collection`, by
default. It calls Gemini embeddings when checking/indexing data. Avoid
unnecessary repeated runs; unchanged input is not re-indexed, but the
dimension compatibility probe may still use the embedding API. The final
deployment reuses the existing 20 indexed records; do not rerun ingestion
unless intentionally updating the policy index.

## Local deployment

From PowerShell in the project directory, activate the existing virtual
environment and edit `.env` in a text editor if configuration needs updating:

```powershell
.\.venv\Scripts\Activate.ps1
```

Create `.env` from `.env.example` if needed, then set the required local
configuration, including `GEMINI_API_KEY`. The existing ChromaDB directory
`data/chroma_db` and collection `hr_policy_collection` must be available for
HR policy retrieval. The database is local and excluded from Git; if it is
missing, policy questions cannot retrieve the existing indexed records.

Start the application:

```powershell
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in a browser. Stop the
server by pressing `Ctrl+C` in the PowerShell terminal where it is running.
Policy questions use the existing local ChromaDB collection and Gemini. Do
not enter sensitive personal information that is not necessary to answer a
policy question; question/history content is sent to Gemini for processing.

## Safe offline tests

Run the explicitly offline test suite:

```powershell
.\.venv\Scripts\python.exe run_offline_tests.py
```

This command uses a dummy API key, disables `.env` loading, blocks live Gemini
chat/embedding methods, and uses synthetic PDFs, fake embeddings, and
temporary ChromaDB storage. It does not access the supplied policy PDF or
production database.

Tests that use Gemini or the real policy/production ChromaDB are not part of
the offline command. They are guarded by explicit opt-in environment
variables. Do not enable those tests for routine verification. Local
application and policy question-answering verification was completed for
Milestone 7 separately from this offline suite.

## Security and deployment notes

- Never put an API key in source code, screenshots, terminal output, or
  `.env.example`.
- Keep `.env`, `.streamlit/secrets.toml`, the policy PDF, and generated data
  out of version control.
- The existing local ChromaDB directory is required for policy retrieval
  and persists across local application restarts; it is not included in Git.
- Local Streamlit execution is the final deployment approach. Hosted
  databases and cloud deployment are not required.
- Confirm policy-document use permission and access expectations before
  sharing the project or its data.
