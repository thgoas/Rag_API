# RAG Abys

Pipeline de RAG (Retrieval-Augmented Generation) analítico com API REST, busca híbrida (vetorial + BM25) e isolamento de documentos por usuário.

## Arquitetura

```
Next.js / qualquer cliente
        │  Bearer JWT (NextAuth)
        ▼
┌───────────────────────┐
│     FastAPI (8000)    │
│  auth • docs • query  │
└──────────┬────────────┘
           │
     ┌─────┴──────┐
     ▼            ▼
 Qdrant       BM25 Index
 (6333)     (config/bm25_index.pkl)
     │
  BAAI/bge-m3
  embeddings
     │
     ▼
  LLM Provider
  (LM Studio / Ollama / Anthropic / OpenAI / Gemini)
```

**Fluxo de busca:** cada pergunta dispara busca semântica (Qdrant) e busca por palavras-chave (BM25) em paralelo. Os resultados são fundidos com **Reciprocal Rank Fusion (RRF)** e passados ao LLM com instruções para responder apenas com o contexto fornecido.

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

Edite `.env` com seus valores:

```dotenv
# Obrigatório — mesmo valor de NEXTAUTH_SECRET do seu Next.js
NEXTAUTH_SECRET=seu-secret-aqui

# Preencha apenas o provider que você vai usar
ANTHROPIC_API_KEY=
OPENAI_API_KEY=
GEMINI_API_KEY=

# Origins permitidas pelo CORS (padrão: Next.js dev)
CORS_ORIGINS=http://localhost:3000
```

### 2. Subir os serviços

```bash
docker compose up --build
```

Na primeira execução o modelo de embeddings `BAAI/bge-m3` (~1,5 GB) será baixado automaticamente e cacheado num volume Docker. As próximas inicializações são imediatas.

| Serviço | URL |
|---------|-----|
| API | http://localhost:8000 |
| Docs interativos (Swagger) | http://localhost:8000/docs |
| Qdrant dashboard | http://localhost:6333/dashboard |

### 3. Parar

```bash
docker compose down          # mantém volumes (dados persistidos)
docker compose down -v       # remove volumes também (dados apagados)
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

> **Atenção com Docker:** se o LLM local (LM Studio / Ollama) roda na sua máquina host, troque `localhost` por `host.docker.internal` no `base_url` do provider em `settings.yaml`.

```yaml
lmstudio:
  base_url: http://host.docker.internal:1234/v1
```

---

## Autenticação

A API usa **API Keys** — sem JWT, sem sessão, stateless. Qualquer cliente que consiga fazer uma requisição HTTP pode integrar.

### Registro e obtenção de chave

```bash
# Criar conta
curl -X POST http://localhost:8000/auth/register \
  -H "Content-Type: application/json" \
  -d '{"email": "voce@exemplo.com", "password": "senha123", "name": "Seu Nome"}'
```

```json
{
  "id": "b3a1c...",
  "email": "voce@exemplo.com",
  "name": "Seu Nome",
  "api_key": "rag_usr_Xk8pQ...",
  "created_at": "2026-05-18T10:00:00"
}
```

Guarde o `api_key` — ele só aparece uma vez no registro. Para recuperá-lo, use `POST /auth/login`.

### Usando a chave nas requisições

Dois formatos aceitos (equivalentes):

```bash
# Opção 1 — header dedicado (recomendado)
curl -H "X-API-Key: rag_usr_Xk8pQ..."

# Opção 2 — Bearer padrão (compatível com clientes que só suportam Authorization)
curl -H "Authorization: Bearer rag_usr_Xk8pQ..."
```

### Endpoints de auth

| Método | Path | Descrição |
|--------|------|-----------|
| `POST` | `/auth/register` | Cria conta, retorna api_key |
| `POST` | `/auth/login` | `{email, password}` → retorna api_key |
| `POST` | `/auth/rotate` | Invalida chave atual e gera nova (requer auth) |
| `GET` | `/auth/me` | Retorna dados do usuário autenticado |

```bash
# Recuperar chave (login)
curl -X POST http://localhost:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email": "voce@exemplo.com", "password": "senha123"}'

# Rotacionar chave (a chave antiga para de funcionar imediatamente)
curl -X POST http://localhost:8000/auth/rotate \
  -H "X-API-Key: rag_usr_Xk8pQ..."
```

---

## API Reference

Todos os endpoints abaixo (exceto `/health`) exigem autenticação via `X-API-Key` ou `Authorization: Bearer`.

### `POST /documents` — Upload de documento

```bash
curl -X POST http://localhost:8000/documents \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@relatorio.pdf"
```

**Resposta:**
```json
{ "filename": "relatorio.pdf", "chunks": 14, "user_id": "user_abc123" }
```

Formatos suportados: `.pdf`, `.csv`, `.txt`

---

### `GET /documents` — Listar documentos do usuário

```bash
curl http://localhost:8000/documents \
  -H "Authorization: Bearer $TOKEN"
```

**Resposta:**
```json
[
  { "filename": "relatorio.pdf", "type": "pdf", "modified_at": "2026-05-18T10:00:00" }
]
```

---

### `DELETE /documents/{filename}` — Remover documento

```bash
curl -X DELETE "http://localhost:8000/documents/relatorio.pdf" \
  -H "Authorization: Bearer $TOKEN"
```

**Resposta:**
```json
{ "filename": "relatorio.pdf", "deleted": true, "bm25_chunks_removed": 14 }
```

---

### `POST /query` — Perguntar ao RAG

```bash
curl -X POST http://localhost:8000/query \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "Qual foi o resultado do trimestre?", "top_k": 3}'
```

**Resposta:**
```json
{
  "answer": "O resultado do trimestre foi...",
  "citations": ["relatorio.pdf:3", "relatorio.pdf:7"],
  "confidence": 0.87
}
```

| Campo | Descrição |
|-------|-----------|
| `question` | Pergunta em linguagem natural |
| `top_k` | Número de chunks recuperados (padrão: `3`) |

---

### `GET /health` — Health check

```bash
curl http://localhost:8000/health
# {"status": "ok"}
```

---

## Integração com Next.js (NextAuth)

O token JWT gerado pelo NextAuth é validado diretamente na API usando o mesmo `NEXTAUTH_SECRET`.

### Configurar o NextAuth para expor o token

Em `pages/api/auth/[...nextauth].ts` (ou `app/api/auth/[...nextauth]/route.ts`):

```ts
export const authOptions = {
  // ...seus providers...
  callbacks: {
    async jwt({ token }) {
      return token; // sub (user id) já está incluído
    },
    async session({ session, token }) {
      session.accessToken = token as unknown as string;
      return session;
    },
  },
};
```

### Fazer chamadas autenticadas

```ts
import { useSession } from "next-auth/react";

export function useRAG() {
  const { data: session } = useSession();

  async function ask(question: string) {
    const res = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/query`, {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${session?.accessToken}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ question, top_k: 3 }),
    });
    return res.json();
  }

  async function uploadDocument(file: File) {
    const form = new FormData();
    form.append("file", file);
    const res = await fetch(`${process.env.NEXT_PUBLIC_API_URL}/documents`, {
      method: "POST",
      headers: { "Authorization": `Bearer ${session?.accessToken}` },
      body: form,
    });
    return res.json();
  }

  return { ask, uploadDocument };
}
```

Adicione ao `.env.local` do Next.js:

```dotenv
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Desenvolvimento local (sem Docker)

```bash
# Criar e ativar virtualenv
python3.9 -m venv .venv
source .venv/bin/activate

# Instalar dependências
pip install -e ".[dev]"

# Criar .env a partir do exemplo
cp .env.example .env

# Subir só o Qdrant via Docker (mais leve que subir tudo)
docker compose up qdrant -d

# Rodar a API com hot-reload
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

# Ou rodar o CLI interativo
python -m src.main
```

---

## Estrutura do projeto

```
rag_abys/
├── config/
│   ├── settings.yaml          # LLM provider, chunk size, retrieval top_k
│   └── bm25_index.pkl         # Índice BM25 persistido (gerado em runtime)
├── src/
│   ├── api/
│   │   ├── app.py             # FastAPI app + CORS
│   │   ├── auth.py            # Validação JWT NextAuth
│   │   ├── deps.py            # Singletons injetados por dependência
│   │   └── routes/
│   │       ├── documents.py   # Upload / listagem / deleção
│   │       └── query.py       # Endpoint de pergunta RAG
│   ├── ingestion/
│   │   ├── loader.py          # PDF / CSV / TXT → Document
│   │   └── chunker.py         # Sentence chunker com overlap
│   ├── indexing/
│   │   ├── vector_store.py    # Qdrant (BAAI/bge-m3, 1024 dim, cosine)
│   │   └── bm25_store.py      # BM25Okapi com filtro por metadados
│   ├── retrieval/
│   │   └── hybrid_retriever.py # RRF fusion (k=60)
│   ├── generation/
│   │   ├── providers.py       # Anthropic / OpenAI-compat providers
│   │   └── rag_chain.py       # Prompt + parse JSON response
│   ├── evaluation/
│   │   └── evaluator.py       # RAGAS: faithfulness, relevancy, recall
│   └── main.py                # CLI interativo
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

---

## Variáveis de ambiente

| Variável | Obrigatória | Descrição |
|----------|-------------|-----------|
| `NEXTAUTH_SECRET` | Sim | Secret do NextAuth para validar JWTs |
| `ANTHROPIC_API_KEY` | Se usar Anthropic | API key da Anthropic |
| `OPENAI_API_KEY` | Se usar OpenAI | API key da OpenAI |
| `GEMINI_API_KEY` | Se usar Gemini | API key do Google Gemini |
| `CORS_ORIGINS` | Não | Origens permitidas, separadas por vírgula (padrão: `http://localhost:3000`) |
| `QDRANT_HOST` | Não | Host do Qdrant (padrão: `localhost`; em Docker: `qdrant`) |
| `QDRANT_PORT` | Não | Porta do Qdrant (padrão: `6333`) |
