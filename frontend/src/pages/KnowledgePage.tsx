import { useSearchParams } from "react-router-dom";
import { useState, useEffect } from "react";
import { DocumentDetailView } from "../components/DocumentDetail";
import { fetchDocuments, fetchStats } from "../api";
import type { DocumentListResponse, KnowledgeStats } from "../api";

export function KnowledgePage() {
  const [searchParams] = useSearchParams();
  const docIdParam = searchParams.get("docId");
  const [selectedDocId, setSelectedDocId] = useState<number | null>(
    docIdParam ? parseInt(docIdParam, 10) : null
  );

  useEffect(() => {
    if (docIdParam) {
      setSelectedDocId(parseInt(docIdParam, 10));
    }
  }, [docIdParam]);

  if (selectedDocId !== null && !isNaN(selectedDocId)) {
    return (
      <DocumentDetailView
        documentId={selectedDocId}
        onClose={() => setSelectedDocId(null)}
      />
    );
  }

  return <KnowledgeOverview onSelectDocument={setSelectedDocId} />;
}

function KnowledgeOverview({
  onSelectDocument,
}: {
  onSelectDocument: (id: number) => void;
}) {
  const [stats, setStats] = useState<KnowledgeStats | null>(null);
  const [listState, setListState] = useState<DocumentListResponse | null>(
    null
  );
  const [searchInput, setSearchInput] = useState("");
  const [loadingList, setLoadingList] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const page = 1;
  const size = 50;

  useEffect(() => {
    Promise.all([fetchStats(), fetchDocuments(page, size, "")])
      .then(([s, l]) => {
        setStats(s);
        setListState(l);
        setLoadingList(false);
      })
      .catch(() => setLoadingList(false));
  }, [page, size]);

  const handleSearch = async () => {
    const q = searchInput.trim();
    setLoadingList(true);
    setError(null);
    try {
      setListState(await fetchDocuments(page, size, q));
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "加载失败");
    } finally {
      setLoadingList(false);
    }
  };

  const documents = listState?.items ?? [];
  const statItems = stats
    ? [
        { label: "文档", value: stats.documents },
        { label: "Chunk", value: stats.chunks },
        { label: "Embedding", value: stats.embeddings },
        { label: "对话", value: stats.conversations },
      ]
    : [];

  return (
    <div className="flex-1 overflow-y-auto p-6 max-w-4xl mx-auto">
      <h1 className="text-lg font-semibold text-text mb-6">知识库</h1>

      {stats && (
        <div className="grid grid-cols-4 gap-4 mb-6">
          {statItems.map(({ label, value }) => (
            <div
              key={label}
              className="bg-white rounded-xl border border-border px-4 py-3"
            >
              <p className="text-2xl font-bold text-text">{value}</p>
              <p className="text-xs text-text-muted mt-1">{label}</p>
            </div>
          ))}
        </div>
      )}

      <div className="mb-4 flex items-center gap-3">
        <input
          value={searchInput}
          onChange={(e) => setSearchInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") handleSearch();
          }}
          placeholder="搜索文档名或标题"
          className="flex-1 rounded-lg border border-border px-4 py-2.5 text-sm text-text placeholder:text-text-muted focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary"
        />
        <button
          onClick={handleSearch}
          className="px-4 py-2.5 text-sm font-medium rounded-lg bg-primary text-white hover:bg-primary-light transition-colors cursor-pointer border-0"
        >
          搜索
        </button>
      </div>

      {error && <p className="text-sm text-red-600 mb-4">⚠️ {error}</p>}

      {loadingList ? (
        <p className="text-sm text-text-muted text-center py-8">
          正在加载文档...
        </p>
      ) : documents.length === 0 ? (
        <p className="text-sm text-text-muted text-center py-8">暂无文档</p>
      ) : (
        <div className="space-y-3">
          {documents.map((doc) => (
            <button
              key={doc.id}
              onClick={() => onSelectDocument(doc.id)}
              className="w-full text-left bg-white rounded-xl border border-border px-5 py-4 hover:border-primary/40 hover:shadow-sm transition-all cursor-pointer"
            >
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <p className="text-sm font-medium text-text truncate">
                    {doc.title ?? doc.filename}
                  </p>
                  <p className="text-xs text-text-muted mt-1 truncate">
                    {doc.filename}
                  </p>
                </div>
                <div className="shrink-0 text-right">
                  <p className="text-xs text-text-muted">
                    {doc.chunk_count} chunks
                  </p>
                  <p className="text-xs text-text-muted mt-1">
                    {doc.ingestion_status === "completed"
                      ? "✅"
                      : doc.ingestion_status === "failed"
                        ? "❌"
                        : "⏳"}
                  </p>
                </div>
              </div>
            </button>
          ))}
        </div>
      )}

      {listState && listState.total > size && (
        <p className="text-xs text-text-muted text-center mt-4">
          共 {listState.total} 条文档，当前显示前 {size} 条
        </p>
      )}
    </div>
  );
}
