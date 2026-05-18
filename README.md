# RAG Abys

Pipeline de RAG (Retrieval-Augmented Generation) analítico com API REST, busca híbrida (vetorial + BM25) e isolamento de documentos por usuário.

## Arquitetura

```
Qualquer cliente (Next.js, mobile, curl, Python...)
        │  X-API-Key: rag_usr_...
        ▼
┌─────────────────────────────────┐
│         FastAPI  :8000          │
│  auth • ingest • docs • query   │
└────────────────┬────────────────┘
                 │
        ┌────────┴────────┐
        ▼                 ▼
    Qdrant :6333      BM25 Index
    (vetorial)      (bm25_index.pkl)
        │
   BAAI/bge-m3
   (1024-dim cosine)
        │
        ▼
   LLM Provider
   (LM Studio / Ollama / Anthropic / OpenAI / Gemini)
```

**Fluxo de ingestão:** arquivos (PDF/CSV/TXT) ou arrays de registros JSON são chunkeados por sentenças e indexados em paralelo no Qdrant (semântico) e BM25 (palavras-chave), sempre com `user_id` no payload.

**Fluxo de busca:** cada pergunta dispara busca semântica + BM25 filtradas por `user_id`. Os resultados são fundidos com **Reciprocal Rank Fusion (RRF, k=60)** e passados ao LLM, que responde apenas com base no contexto fornecido.

---

## Requisitos

- Docker e Docker Compose v2
- (para rodar local sem Docker) Python 3.9+

---

## Quick start com Docker Compose

### 1. Configurar variáveis de ambiente

```bash
cp .env.example .env
```

Edite `.env`:

```dotenv
# Preencha apenas o provider LLM que você vai usar
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
GEMINI_API_KEY=

# Origins permitidas pelo CORS
CORS_ORIGINS=http://localhost:3000
```

### 2. Subir os serviços

```bash
docker compose up --build
```

Na primeira execução o modelo `BAAI/bge-m3` (~1,5 GB) é baixado e cacheado num volume Docker. As próximas inicializações são imediatas.

| Serviço | URL |
|---------|-----|
| API | http://localhost:8000 |
| Swagger (docs interativos) | http://localhost:8000/docs |
| Qdrant dashboard | http://localhost:6333/dashboard |

### 3. Parar

```bash
docker compose down      # mantém volumes (dados persistidos)
docker compose down -v   # apaga volumes também
```

---

## Configuração do LLM

Edite `config/settings.yaml` para trocar o provider ativo:

```yaml
generation:
  provider: lmstudio   # anthropic | openai | lmstudio | ollama | gemini
```

| Provider | Requisito |
|----------|-----------|
| `lmstudio` | LM Studio rodando em `localhost:1234` |
| `ollama` | Ollama rodando em `localhost:11434` |
| `anthropic` | Variável `ANTHROPIC_API_KEY` |
| `openai` | Variável `OPENAI_API_KEY` |
| `gemini` | Variável `GEMINI_API_KEY` |

> **Rodando em Docker com LLM local:** troque `localhost` por `host.docker.internal` no `base_url` do provider em `settings.yaml`.

```yaml
lmstudio:
  base_url: http://host.docker.internal:1234/v1
```

---

## Autenticação

A API usa **API Keys** — sem JWT, sem sessão, stateless. Funciona com qualquer cliente HTTP.

O registro é **restrito ao admin**. O admin inicial é criado automaticamente no startup a partir das variáveis `ADMIN_EMAIL` e `ADMIN_PASSWORD`.

### Startup — criação do admin

Configure no `.env`:

```dotenv
ADMIN_EMAIL=admin@suaempresa.com
ADMIN_PASSWORD=senha-segura
```

No primeiro `docker compose up`, a API imprime:

```
[startup] Admin created — api_key: rag_usr_Xk8pQ...
```

Guarde essa chave — ela é a única forma de criar novos usuários.

### Criar usuário (somente admin)

```bash
curl -X POST http://localhost:8000/auth/register \
  -H "X-API-Key: rag_usr_ADMIN..." \
  -H "Content-Type: application/json" \
  -d '{
    "email": "joao@empresa.com",
    "password": "senha123",
    "name": "João",
    "llm": {
      "provider": "lmstudio",
      "model": "qwen/qwen3-vl-4b",
      "base_url": "http://localhost:1234/v1",
      "max_tokens": 512
    }
  }'
```

O campo `llm` é opcional — se omitido, o usuário usa o provider do `settings.yaml`.

```json
{
  "id": "b3a1c...",
  "email": "joao@empresa.com",
  "name": "João",
  "api_key": "rag_usr_AbCd...",
  "created_at": "2026-05-18T10:00:00"
}
```

### Usando a chave

Dois formatos aceitos (equivalentes):

```bash
# Header dedicado (recomendado)
-H "X-API-Key: rag_usr_AbCd..."

# Bearer padrão (para clientes que só aceitam Authorization)
-H "Authorization: Bearer rag_usr_AbCd..."
```

### Endpoints de auth

| Método | Path | Acesso | Descrição |
|--------|------|--------|-----------|
| `POST` | `/auth/register` | Admin | Cria usuário, retorna `api_key` |
| `POST` | `/auth/login` | Público | `{email, password}` → retorna `api_key` |
| `POST` | `/auth/rotate` | Autenticado | Invalida chave atual e gera nova |
| `PATCH` | `/auth/users/{id}/llm` | Admin | Atualiza o LLM de um usuário |
| `GET` | `/auth/me` | Autenticado | Retorna dados do usuário autenticado |

```bash
# Login (recuperar chave)
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "joao@empresa.com", "password": "senha123"}'

# Rotacionar chave
curl -X POST http://localhost:8000/auth/rotate \
  -H "X-API-Key: rag_usr_AbCd..."

# Atualizar LLM de um usuário (admin)
curl -X PATCH http://localhost:8000/auth/users/{user_id}/llm \
  -H "X-API-Key: rag_usr_ADMIN..." \
  -H "Content-Type: application/json" \
  -d '{ "provider": "anthropic", "model": "claude-opus-4-7" }'
```

### LLM por usuário

Cada usuário pode ter seu próprio provider de LLM. Quando configurado, sobrescreve o `settings.yaml` apenas para as queries desse usuário.

| Campo | Descrição |
|-------|-----------|
| `provider` | `anthropic` \| `openai` \| `lmstudio` \| `ollama` \| `gemini` |
| `model` | Nome do modelo (ex: `claude-opus-4-7`, `gpt-4o`) |
| `base_url` | Necessário para `lmstudio` e `ollama` |
| `max_tokens` | Limite de tokens na resposta |

Se o usuário não tiver LLM configurado, usa o provider definido em `config/settings.yaml`.

---

## API Reference

Todos os endpoints abaixo exigem autenticação via `X-API-Key` ou `Authorization: Bearer`.

---

### `POST /documents` — Upload de arquivo

Suporta `.pdf`, `.csv` e `.txt`.

```bash
curl -X POST http://localhost:8000/documents \
  -H "X-API-Key: rag_usr_..." \
  -F "file=@relatorio.pdf"
```

```json
{ "filename": "relatorio.pdf", "chunks": 14, "user_id": "..." }
```

---

### `GET /documents` — Listar documentos do usuário

```bash
curl http://localhost:8000/documents \
  -H "X-API-Key: rag_usr_..."
```

```json
[
  { "filename": "relatorio.pdf", "type": "pdf", "modified_at": "2026-05-18T10:00:00" }
]
```

---

### `DELETE /documents/{filename}` — Remover documento

```bash
curl -X DELETE http://localhost:8000/documents/relatorio.pdf \
  -H "X-API-Key: rag_usr_..."
```

```json
{ "filename": "relatorio.pdf", "deleted": true, "bm25_chunks_removed": 14 }
```

---

### `POST /ingest/records` — Ingestão de registros externos

Você busca os dados onde quiser (banco de dados, API, planilha) e manda o array para embedar. A API não precisa saber de onde veio.

```bash
curl -X POST http://localhost:8000/ingest/records \
  -H "X-API-Key: rag_usr_..." \
  -H "Content-Type: application/json" \
  -d '{
    "source_name": "atas_reuniao",
    "text_field": "ata",
    "metadata_fields": ["id", "titulo"],
    "records": [
      { "id": 1, "titulo": "Reunião Q1", "ata": "Discutimos o orçamento..." },
      { "id": 2, "titulo": "Contrato X", "ata": "Cláusula 1 define..." }
    ]
  }'
```

```json
{ "source_name": "atas_reuniao", "rows_processed": 2, "chunks_indexed": 5, "user_id": "..." }
```

| Campo | Descrição |
|-------|-----------|
| `records` | Array de objetos JSON com os dados |
| `text_field` | Chave cujo valor vira o texto dos chunks |
| `metadata_fields` | Chaves extras salvas como metadados (aparecem nas citações) |
| `source_name` | Identificador da fonte — reenviar o mesmo `source_name` substitui os dados anteriores |

---

### `POST /query` — Perguntar ao RAG

```bash
curl -X POST http://localhost:8000/query \
  -H "X-API-Key: rag_usr_..." \
  -H "Content-Type: application/json" \
  -d '{"question": "Qual foi o resultado do trimestre?", "top_k": 3}'
```

```json
{
  "answer": "O resultado do trimestre foi...",
  "citations": ["relatorio.pdf:3", "atas_reuniao:7"],
  "confidence": 0.87
}
```

| Campo | Descrição |
|-------|-----------|
| `question` | Pergunta em linguagem natural |
| `top_k` | Chunks recuperados (padrão: `3`) |

---

### `GET /health`

```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

---

## Integração com Next.js

```ts
// hooks/useRAG.ts
export function useRAG(apiKey: string) {
  const base = process.env.NEXT_PUBLIC_API_URL!;
  const headers = { "X-API-Key": apiKey, "Content-Type": "application/json" };

  async function ask(question: string) {
    const res = await fetch(`${base}/query`, {
      method: "POST",
      headers,
      body: JSON.stringify({ question, top_k: 3 }),
    });
    return res.json();
  }

  async function uploadFile(file: File) {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${base}/documents`, {
      method: "POST",
      headers: { "X-API-Key": apiKey },
      body: form,
    });
    return res.json();
  }

  async function ingestRecords(records: object[], textField: string, sourceName: string) {
    const res = await fetch(`${base}/ingest/records`, {
      method: "POST",
      headers,
      body: JSON.stringify({ records, text_field: textField, source_name: sourceName }),
    });
    return res.json();
  }

  return { ask, uploadFile, ingestRecords };
}
```

```dotenv
# .env.local
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Desenvolvimento local (sem Docker)

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

# Sobe só o Qdrant
docker compose up qdrant -d

# API com hot-reload
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

# CLI interativo
python -m src.main
```

---

## Estrutura do projeto

```
rag_abys/
├── config/
│   ├── settings.yaml             # LLM provider, chunk size, retrieval top_k
│   └── bm25_index.pkl            # Índice BM25 persistido (gerado em runtime)
├── data/
│   └── users.db                  # SQLite com usuários e API keys (gerado em runtime)
├── src/
│   ├── api/
│   │   ├── app.py                # FastAPI app + CORS + seed do admin no startup
│   │   ├── auth.py               # Middleware de API key (X-API-Key / Bearer)
│   │   ├── db.py                 # SQLModel User (com LLM config) + SQLite engine
│   │   ├── deps.py               # Singletons (Qdrant, BM25, chain...)
│   │   └── routes/
│   │       ├── auth.py           # register / login / rotate / llm / me
│   │       ├── documents.py      # upload / listagem / deleção de arquivos
│   │       ├── ingest_records.py # ingestão de registros JSON externos
│   │       └── query.py          # pergunta ao RAG (usa LLM do usuário)
│   ├── ingestion/
│   │   ├── loader.py             # PDF / CSV / TXT → Document
│   │   └── chunker.py            # Sentence chunker com overlap configurável
│   ├── indexing/
│   │   ├── vector_store.py       # Qdrant (BAAI/bge-m3, 1024-dim, cosine)
│   │   └── bm25_store.py         # BM25Okapi com filtro por metadados
│   ├── retrieval/
│   │   └── hybrid_retriever.py   # RRF fusion (k=60)
│   ├── generation/
│   │   ├── providers.py          # Anthropic / OpenAI-compat providers
│   │   └── rag_chain.py          # Prompt estruturado + parse JSON
│   ├── evaluation/
│   │   └── evaluator.py          # RAGAS: faithfulness, relevancy, recall
│   └── main.py                   # CLI interativo
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

---

## Variáveis de ambiente

| Variável | Obrigatória | Descrição |
|----------|-------------|-----------|
| `ADMIN_EMAIL` | Sim | Email do admin criado no startup |
| `ADMIN_PASSWORD` | Sim | Senha do admin criado no startup |
| `ANTHROPIC_API_KEY` | Se usar Anthropic | API key da Anthropic |
| `OPENAI_API_KEY` | Se usar OpenAI | API key da OpenAI |
| `GEMINI_API_KEY` | Se usar Gemini | API key do Google Gemini |
| `CORS_ORIGINS` | Não | Origens CORS separadas por vírgula (padrão: `http://localhost:3000`) |
| `QDRANT_HOST` | Não | Host do Qdrant (padrão: `localhost`; Docker: `qdrant`) |
| `QDRANT_PORT` | Não | Porta do Qdrant (padrão: `6333`) |
