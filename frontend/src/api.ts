import type {
  AskRequest,
  AskResponse,
  Conversation,
  Message,
  IngestionJob,
  Citation,
  AskMetadata,
} from "./types";

const BASE: string = import.meta.env.VITE_API_BASE_URL
  ?? (import.meta.env.DEV ? "http://localhost:8001" : "");

export async function askQuestion(req: AskRequest): Promise<AskResponse> {
  const res = await fetch(`${BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

export interface StreamCallbacks {
  onContent: (text: string) => void;
  onMetadata: (metadata: AskMetadata) => void;
  onCitations: (citations: Citation[]) => void;
  onError: (message: string) => void;
  onDone: () => void;
}

export async function askQuestionStream(
  req: AskRequest,
  callbacks: StreamCallbacks,
): Promise<void> {
  const res = await fetch(`${BASE}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...req, stream: true }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }

  const reader = res.body?.getReader();
  if (!reader) throw new Error("No response body");

  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n\n");
    buffer = lines.pop() ?? "";

    for (const line of lines) {
      const dataLine = line.trim().split("\n").find((l) => l.startsWith("data: "));
      if (!dataLine) continue;

      const payload = dataLine.slice("data: ".length);
      if (payload === "[DONE]") {
        callbacks.onDone();
        return;
      }

      try {
        const event = JSON.parse(payload);
        switch (event.event) {
          case "content":
            callbacks.onContent(event.text);
            break;
          case "metadata":
            callbacks.onMetadata({
              processing_time_ms: event.processing_time_ms,
              chunk_count: event.chunk_count,
              retrieval_methods: event.retrieval_methods,
            });
            break;
          case "citations":
            callbacks.onCitations(event.citations);
            break;
          case "error":
            callbacks.onError(event.message);
            break;
        }
      } catch {
        // Skip malformed SSE lines
      }
    }
  }
  callbacks.onDone();
}

export async function createConversation(title: string): Promise<Conversation> {
  const res = await fetch(`${BASE}/conversations`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function listConversations(): Promise<Conversation[]> {
  const res = await fetch(`${BASE}/conversations`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function getMessages(conversationId: string): Promise<Message[]> {
  const res = await fetch(`${BASE}/conversations/${conversationId}/messages`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function startIngestion(sourcePaths: string[]): Promise<{ job_id: string; status: string }> {
  const res = await fetch(`${BASE}/ingestion`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source_paths: sourcePaths }),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function uploadFiles(files: File[]): Promise<{ job_id: string; status: string }[]> {
  const results = await Promise.all(
    files.map(async (file) => {
      const formData = new FormData();
      formData.append("file", file, file.name);
      const res = await fetch(`${BASE}/ingestion`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status} for ${file.name}`);
      return res.json() as Promise<{ job_id: string; status: string }>;
    })
  );
  return results;
}

export async function getIngestionJob(jobId: string): Promise<IngestionJob> {
  const res = await fetch(`${BASE}/ingestion/jobs/${jobId}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export interface KnowledgeStats {
  documents: number;
  chunks: number;
  embeddings: number;
  conversations: number;
  recent_ingestion_jobs: {
    id: string;
    source_path: string;
    status: string;
    documents_imported: number;
    chunks_created: number;
    created_at: string | null;
  }[];
}

export async function fetchStats(): Promise<KnowledgeStats> {
  const res = await fetch(`${BASE}/stats`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export interface DocumentListItem {
  readonly id: number;
  readonly filename: string;
  readonly source_path: string;
  readonly title: string | null;
  readonly content_type: string | null;
  readonly file_size: number | null;
  readonly chunk_count: number;
  readonly ingestion_status: string | null;
  readonly created_at: string | null;
  readonly updated_at: string | null;
}

export interface DocumentListResponse {
  readonly items: readonly DocumentListItem[];
  readonly total: number;
  readonly page: number;
  readonly size: number;
}

export interface DocumentChunk {
  readonly id: number;
  readonly chunk_index: number;
  readonly content: string;
  readonly token_count: number | null;
  readonly heading: string | null;
  readonly section_path: string | null;
  readonly start_char: number | null;
  readonly end_char: number | null;
}

export interface DocumentDetail extends DocumentListItem {
  readonly chunks: readonly DocumentChunk[];
}

function buildDocumentQuery(page: number, size: number, q?: string): string {
  const params = new URLSearchParams({
    page: String(page),
    size: String(size),
  });
  const keyword = q?.trim();
  if (keyword) {
    params.set("q", keyword);
  }
  return params.toString();
}

export async function fetchDocuments(page: number, size: number, q?: string): Promise<DocumentListResponse> {
  const res = await fetch(`${BASE}/documents?${buildDocumentQuery(page, size, q)}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function fetchDocumentDetail(id: number): Promise<DocumentDetail> {
  const res = await fetch(`${BASE}/documents/${id}`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function deleteDocument(id: number): Promise<{ readonly deleted: boolean }> {
  const res = await fetch(`${BASE}/documents/${id}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}
