# [SchemaLink](https://schemalink.biodata.di.unimi.it/)

<img src="https://github.com/AnacletoLAB/schemalink-webapp/blob/main/apps/arrows-ts/public/arrows_logo.svg" alt="SchemaLink logo" width="300" />

Web-based tool for drawing schemas.


## Run locally

1. Git clone/Download and unzip [​schemalink-webapp](https://github.com/AnacletoLAB/schemalink-webapp)​ and [​schemalink-api](https://github.com/AnacletoLAB/schemalink-api)​.

2. Install and start postgres on port 5432. For instance, on MacOS:
    - brew install postgresql
    - brew services start postgresql
    - dropdb Authentication
    - createdb Authentication
    - psql -d Authentication -f schemalink-api/authentication_database.sql
    - createuser -s postgres 
    - psql -d postgres
    - ALTER USER postgres WITH password 'unimi'; 
    - \q
    
    Note: Ensure postgres runs on port 5432 (check that the port is free).

3. Install and start ChromaDB. For instance, on MacOS:
    - brew install sqlite3
    - pip install -r schemalink-api/requirements.txt
    - sqlite3 schemalink-api/chroma_data/chroma.sqlite3 < schemalink-api/vector_store.sql
    - chroma run --port 8001 --path schemalink-api/chroma_data
    - in another tab: cd schemalink-api && python build_embeddings.py (once, after step 5's `.env` is ready; add `--provider open` or `--provider openai` to index for one provider only)
    
    Note: Ensure ChromaDB runs on port 8001 (check that the port is free).

4. Open a new shell tab, and start the SchemaLink extraction engine:
    - git clone https://github.com/BioDataUniMI/schemalink-engine.git (or download and unzip it)
    - cd schemalink-engine
    - pip install -r requirements.txt
    - export OPENAI_API_KEY=sk-your-key-here
    - python production_server.py
    
    Note: Ensure the engine runs on port 15002 (check that the port is free).
    
    The engine is required for extractions. On the first extraction, it will automatically
    download the OAK ontology SQLite databases needed by the schema (e.g. MONDO, CHEBI) from
    the bbop-sqlite S3 bucket and cache them in ~/.data/oaklib/. This may take a few minutes
    depending on the schema. Subsequent extractions are instant.

5. Open a new shell tab, and start the API:
    - cd schemalink-api
    - cp -n .env.template .env
    - Open `.env` and fill in your values:
        - `DATABASE_URL` — connection URL for your database
        - `SECRET_KEY` — a private, randomly generated signing key
        - `OPENAI_API_KEY` — required for intelligent operations
        - `ADMIN_EMAIL` and `EMAIL_PASSWORD` — required for gmail-based functionalities (app password can be generated at: https://myaccount.google.com/apppasswords)
        - `SCHEMALINK_ENGINE_URL` — set to `http://localhost:15002/engine/api/v1/extract`
    - python -m uvicorn main:app --port 8000
    
    Note: Ensure the API runs on port 8000 (check that the port is free).
    
6. Open a new shell tab, and start the webapp:
    - cd schemalink-webapp
    - cp -n apps/arrows-ts/.env.template apps/arrows-ts/.env
    - Review the API endpoints in `apps/arrows-ts/.env` before starting. The template uses the hosted API.
    - npm install
    - npm audit fix
    - npx nx serve arrows-ts
    
    Note: Ensure the webapp runs on port 4200 (check that the port is free). 
    
7. Log-in webapp (browser --> localhost:4200) with admin credentials (can be edited): usr="schemalink"; pwd="Admin123!". Edit admin e-mail to exploit gmail-based functionalities. 


## Issues and Feedback

To report a problem that needs fixing, please create an
[issue](https://github.com/AnacletoLAB/schemalink-webapp/issues).

For suggestions and feedback, please start a
[discussion](https://github.com/AnacletoLAB/schemalink-webapp/discussions).

## Code structure

- `main.py`: creates the app and mounts the routers.
- `routers/`: the endpoints, one module for each area. `routers/generation.py` has the ones that ask a model.
- `generation/`: schema generation. `questions.py` checks which questions a schema can answer, `monitor.py` watches a schema
  while the user edits it, with a small model: first the evident errors of each entry, then `meaning.py` compares what the
  entries mean. `review.py` does a deeper review with the main model, when the user asks for it. `operations.py` lists every operation with its instructions, examples and
  handler; `context.py` chooses what the model reads about the schema, so that the prompt stays short; `handlers.py`
  applies the replies of the model; `service.py` runs the steps in order.
- `routers/memory.py`: what the server remembers of each schema: the last results of the monitor and the decisions of the user.
- `routers/schemas.py`: the schemas that users keep in their account instead of the browser: up to 10, saved from the Gold plan.
- `routers/articles.py`: the arXiv search, which the page cannot call directly.
  It trusts only the signed cookie of the login, which `/api/auth/renew/` extends while the page is in use.
- `pgschema/`: PG-Schema import and export. `pgschema/grammar/` is generated by ANTLR.
- `ontologies/`: ontology list, cache and definitions.
- `background.py`: scheduled jobs and startup. `dependencies.py`: database session and shared settings.
- `llm_provider.py`: calls to Ollama and OpenAI. `server_load.py`: how much the Ollama server is slowed down.

Tests: `python -m unittest test_schema_operations test_llm_provider test_extractions test_memory test_schemas test_articles`

## Generation with open models

Each provider uses its own embeddings: `qwen3-embedding:0.6b` on Ollama for the
open routes (`/api/open/`), `text-embedding-3-small` for the OpenAI routes (`/api/openai/`). The open routes
need no OpenAI key. Each model has its own Chroma collections, created by
`python build_embeddings.py`: run it again after changing the model or the
examples. Set `OLLAMA_BASE_URL` to the native
Ollama server root (no `/v1` or `/api` suffix). The default is
`http://127.0.0.1:11435`. For a remote server listening on loopback, run
this on the API host after verifying the SSH host key:

```sh
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:11435:127.0.0.1:11434 user@ollama-host
```

Keep the tunnel open. Check `curl -fsS http://127.0.0.1:11435/api/tags` for
`qwen3.5:35b` and `qwen3-embedding:0.6b` (`ollama pull qwen3-embedding:0.6b`). The open routes use Ollama for generation and explanations,
with JSON Schema validation for structured operations. They never retry on
GPT. Protect both sets of generation routes with access controls and quotas
before exposing the service. Extraction uses a separate engine.
