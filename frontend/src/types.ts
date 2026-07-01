export interface Citation {
  chunk_id: number;
  document_id?: number;
  source_doc: string;
  section_path?: string;
  chunk_index?: number;
  display_label?: string;
  heading?: string;
  content_preview?: string;
  score?: number;
}

export interface AskRequest {
  question: string;
  conversation_id?: string;
  stream?: boolean;
}

export interface AskMetadata {
  processing_time_ms: number;
  chunk_count: number;
  retrieval_methods: string[];
}

export interface AskResponse {
  answer: string;
  citations: Citation[];
  metadata: AskMetadata;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface Message {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  citations?: Citation[];
  created_at: string;
}

export interface IngestionJob {
  id: string;
  status: "pending" | "processing" | "completed" | "failed";
  total_chunks: number;
  processed_chunks: number;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}
