# HR Policy AI Assistant

A Gemini-only HR policy question-answering application. The standalone
ingestion command processes the policy PDF and stores chunks in local
persistent ChromaDB. The Streamlit application retrieves relevant chunks,
then uses Gemini to answer policy questions. Conversation history stays in
the current Streamlit session.

## Requirements

- Python 3.14
- A Gemini API key
- Permission to use the HR policy PDF with this application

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

The application currently reads configuration from process environment
variables and the local `.env` file. It does **not** currently read
`st.secrets`; Streamlit Community Cloud secrets integration is planned for
Milestone 7.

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
dimension compatibility probe may still use the embedding API.

## Start the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. Policy questions use the existing
ChromaDB collection and Gemini. Do not enter sensitive personal information
that is not necessary to answer a policy question; question/history content
is sent to Gemini for processing.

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
variables. Do not enable those tests for routine verification; live Gemini
verification is deferred to Milestone 7 and requires separate approval.

## Security and deployment notes

- Never put an API key in source code, screenshots, terminal output, or
  `.env.example`.
- Keep `.env`, `.streamlit/secrets.toml`, the policy PDF, and generated data
  out of version control.
- The local ChromaDB directory is for development and is not durable cloud
  storage.
- Streamlit Community Cloud secrets integration and a durable hosted
  ChromaDB solution remain planned for Milestone 7.
- Confirm policy-document distribution permission and access expectations
  before any public deployment.
