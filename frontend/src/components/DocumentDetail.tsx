import { useEffect, useState } from "react";
import type { DocumentDetail } from "../api";
import { fetchDocumentDetail } from "../api";

interface DocumentDetailViewProps {
  documentId: number;
  onClose: () => void;
}

export function DocumentDetailView({ documentId, onClose }: DocumentDetailViewProps) {
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = async (): Promise<void> => {
      setLoading(true);
      setError(null);
      try {
        setDetail(await fetchDocumentDetail(documentId));
      } catch (e: unknown) {
        setError(e instanceof Error ? e.message : "加载文档详情失败");
      } finally {
        setLoading(false);
      }
    };
    void load();
  }, [documentId]);

  if (loading) {
    return (
      <div className="flex items-center justify-center h-full text-text-muted text-sm">
        加载中...
      </div>
    );
  }

  if (error || !detail) {
    return (
      <div className="flex flex-col items-center justify-center h-full text-text-muted text-sm gap-2">
        <p>{error ?? "文档不存在"}</p>
        <button onClick={onClose} className="text-primary hover:underline cursor-pointer border-0 bg-transparent">返回</button>
      </div>
    );
  }

  const totalTokens = detail.chunks.reduce((sum, c) => sum + (c.token_count ?? 0), 0);

  return (
    <div className="flex flex-col h-full bg-white">
      {/* Header */}
      <div className="shrink-0 border-b border-border px-6 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={onClose}
              className="shrink-0 text-text-muted hover:text-text text-lg cursor-pointer border-0 bg-transparent p-0"
            >←</button>
            <div className="min-w-0">
              <h1 className="text-base font-semibold text-text truncate">{detail.title ?? detail.filename}</h1>
              <p className="text-xs text-text-muted mt-0.5 truncate">{detail.source_path}</p>
            </div>
          </div>
        </div>
        <div className="flex gap-4 mt-2 text-xs text-text-muted">
          <span>{detail.chunk_count} chunks</span>
          <span>{totalTokens.toLocaleString()} tokens</span>
          <span className={detail.ingestion_status === "completed" ? "text-emerald-600" : "text-amber-600"}>
            {detail.ingestion_status === "completed" ? "已完成" : detail.ingestion_status}
          </span>
          <span>{new Date(detail.created_at ?? detail.updated_at ?? "").toLocaleDateString("zh-CN")}</span>
        </div>
      </div>

      {/* Chunk list */}
      <div className="flex-1 overflow-y-auto px-6 py-4 space-y-3">
        {detail.chunks.length === 0 ? (
          <p className="text-sm text-text-muted text-center py-8">暂无 chunk 数据</p>
        ) : (
          detail.chunks.map((chunk) => (
            <div key={chunk.id} className="border border-border rounded-lg px-4 py-3">
              <div className="flex items-center justify-between gap-3 text-xs text-text-muted mb-2">
                <span className="font-medium text-text">#{chunk.chunk_index}</span>
                {chunk.heading && <span className="truncate">{chunk.heading}</span>}
                <span className="shrink-0">{chunk.token_count ?? 0} tokens</span>
              </div>
              {chunk.section_path && (
                <p className="text-xs text-text-muted mb-1.5 truncate">{chunk.section_path}</p>
              )}
              <p className="text-sm text-text whitespace-pre-wrap break-words leading-relaxed max-h-40 overflow-y-auto">
                {chunk.content}
              </p>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
