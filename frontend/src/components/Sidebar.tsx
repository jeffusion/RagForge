import { useEffect, useRef, useState } from "react";
import type { Conversation } from "../types";
import type {
  DocumentListResponse,
} from "../api";
import {
  fetchDocuments,
  getIngestionJob,
  startIngestion,
  uploadFiles,
} from "../api";

type Tab = "chat" | "knowledge";

interface SidebarProps {
  tab: Tab;
  conversations: Conversation[];
  onTabChange: (tab: Tab) => void;
  onSelectConversation: (id: string) => void;
  onNewChat: () => void;
  onShowIngest: () => void;
  onSelectDocument: (id: number) => void;
}

export function Sidebar({ tab, conversations, onTabChange, onSelectConversation, onNewChat, onShowIngest, onSelectDocument }: SidebarProps) {
  return (
    <div className="w-72 bg-sidebar text-white flex flex-col h-full">
      <div className="flex border-b border-sidebar-hover">
        <button
          onClick={() => onTabChange("chat")}
          className={`flex-1 px-3 py-2.5 text-xs font-medium transition-colors cursor-pointer border-0 ${
            tab === "chat" ? "text-white bg-sidebar-hover" : "text-slate-400 hover:text-white"
          }`}
        >对话</button>
        <button
          onClick={() => onTabChange("knowledge")}
          className={`flex-1 px-3 py-2.5 text-xs font-medium transition-colors cursor-pointer border-0 ${
            tab === "knowledge" ? "text-white bg-sidebar-hover" : "text-slate-400 hover:text-white"
          }`}
        >知识库</button>
      </div>

      {tab === "chat" ? (
        <>
          <div className="p-3 border-b border-sidebar-hover">
            <button
              onClick={onNewChat}
              className="w-full px-3 py-2 text-sm font-medium bg-primary hover:bg-primary-light rounded-lg transition-colors cursor-pointer border-0 text-white"
            >+ 新对话</button>
          </div>
          <div className="flex-1 overflow-y-auto p-2 space-y-1">
            {conversations.length === 0 && (
              <p className="text-xs text-slate-400 text-center py-4">暂无对话历史</p>
            )}
            {conversations.map((conv) => (
              <button
                key={conv.id}
                onClick={() => onSelectConversation(conv.id)}
                className="w-full text-left px-3 py-2 text-sm rounded-lg transition-colors cursor-pointer border-0 text-slate-300 hover:bg-sidebar-hover hover:text-white bg-transparent"
              >
                <span className="block truncate">{conv.title}</span>
                <span className="block text-xs text-slate-500 mt-0.5">
                  {new Date(conv.updated_at).toLocaleDateString("zh-CN")}
                </span>
              </button>
            ))}
          </div>
        </>
      ) : (
        <>
          <DataPanel onSelectDocument={onSelectDocument} />
          <div className="p-3 border-t border-sidebar-hover">
            <button
              onClick={onShowIngest}
              className="w-full px-3 py-2 text-sm text-slate-300 hover:text-white hover:bg-sidebar-hover rounded-lg transition-colors cursor-pointer border-0 bg-transparent"
            >📥 文档导入</button>
          </div>
        </>
      )}
    </div>
  );
}

function DataPanel({ onSelectDocument }: { onSelectDocument: (id: number) => void }) {
  const [listState, setListState] = useState<DocumentListResponse | null>(null);
  const [loadingList, setLoadingList] = useState(true);

  const page = 1;
  const size = 30;

  useEffect(() => {
    fetchDocuments(page, size, "")
      .then(setListState)
      .catch(() => {})
      .finally(() => setLoadingList(false));
  }, [page, size]);

  const documents = listState?.items ?? [];

  return (
    <div className="flex-1 overflow-y-auto p-3 space-y-2">
      {loadingList ? (
        <p className="text-xs text-slate-400 text-center py-4">加载中...</p>
      ) : documents.length === 0 ? (
        <p className="text-xs text-slate-400 text-center py-4">暂无文档</p>
      ) : (
        <div className="space-y-1">
          {documents.map((doc) => (
            <button
              key={doc.id}
              onClick={() => onSelectDocument(doc.id)}
              className="w-full text-left bg-sidebar-hover/40 rounded-lg px-3 py-2 hover:bg-sidebar-hover/70 transition-colors cursor-pointer border-0 bg-transparent"
            >
              <p className="text-sm text-white truncate">{doc.title ?? doc.filename}</p>
              <p className="text-[11px] text-slate-400 mt-0.5">{doc.chunk_count} chunks · {formatStatus(doc.ingestion_status)}</p>
            </button>
          ))}
        </div>
      )}
      {listState && listState.total > size && (
        <p className="text-[11px] text-slate-500 text-center">{listState.total} 条文档</p>
      )}
    </div>
  );
}

function formatStatus(status: string | null): string {
  switch (status) {
    case "completed": return "✅";
    case "failed": return "❌";
    case "processing": return "⏳";
    default: return "⏳";
  }
}

interface IngestPanelProps {
  onClose: () => void;
}

export function IngestPanel({ onClose }: IngestPanelProps) {
  const [files, setFiles] = useState<File[]>([]);
  const [paths, setPaths] = useState("");
  const [jobIds, setJobIds] = useState<string[]>([]);
  const [jobStatuses, setJobStatuses] = useState<Record<string, string>>({});
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (jobIds.length === 0) return;
    const allDone = jobIds.every(id => {
      const s = jobStatuses[id];
      return s === "completed" || s === "failed";
    });
    if (allDone) return;

    const interval = setInterval(async () => {
      const updates: Record<string, string> = {};
      for (const id of jobIds) {
        const cur = jobStatuses[id];
        if (cur === "completed" || cur === "failed") continue;
        try {
          const job = await getIngestionJob(id);
          updates[id] = job.status;
        } catch { /* ignore */ }
      }
      if (Object.keys(updates).length > 0) {
        setJobStatuses(prev => ({ ...prev, ...updates }));
      }
    }, 2000);
    return () => clearInterval(interval);
  }, [jobIds, jobStatuses]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files) {
      setFiles(prev => [...prev, ...Array.from(e.target.files!)]);
    }
  };

  const handleRemoveFile = (index: number) => {
    setFiles(prev => prev.filter((_, i) => i !== index));
  };

  const handleUpload = async () => {
    if (!files.length && !paths.trim()) return;
    setLoading(true);
    setError(null);
    try {
      if (files.length > 0) {
        const results = await uploadFiles(files);
        const ids = results.map(r => r.job_id);
        const statuses: Record<string, string> = {};
        results.forEach(r => { statuses[r.job_id] = r.status; });
        setJobIds(ids);
        setJobStatuses(statuses);
      } else {
        const pathList = paths.split("\n").map(p => p.trim()).filter(Boolean);
        const result = await startIngestion(pathList);
        setJobIds([result.job_id]);
        setJobStatuses({ [result.job_id]: result.status });
      }
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : "导入失败");
    } finally {
      setLoading(false);
    }
  };

  const acceptedExts = ".md,.txt,.pdf,.html,.htm,.docx,.pptx";

  return (
    <div className="fixed inset-0 bg-black/40 flex items-center justify-center z-50">
      <div className="bg-white rounded-xl shadow-xl w-full max-w-md p-6 max-h-[80vh] flex flex-col">
        <div className="flex items-center justify-between mb-4 shrink-0">
          <h2 className="text-lg font-semibold text-text">文档导入</h2>
          <button onClick={onClose} className="text-text-muted hover:text-text text-xl cursor-pointer border-0 bg-transparent p-0">×</button>
        </div>

        <div
          onClick={() => inputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            if (e.dataTransfer.files.length) {
              setFiles(prev => [...prev, ...Array.from(e.dataTransfer.files)]);
            }
          }}
          className="border-2 border-dashed border-border rounded-lg p-6 text-center cursor-pointer hover:border-primary/40 transition-colors shrink-0"
        >
          <p className="text-sm text-text-muted">拖拽文件到此处，或点击选择</p>
          <p className="text-xs text-text-muted mt-1">支持 {acceptedExts}</p>
          <input
            ref={inputRef}
            type="file"
            multiple
            accept={acceptedExts}
            onChange={handleFileChange}
            className="hidden"
          />
        </div>

        {files.length > 0 && (
          <div className="mt-3 space-y-1.5 overflow-y-auto max-h-32 shrink-0">
            {files.map((file, i) => (
              <div key={`${file.name}-${i}`} className="flex items-center gap-2 text-sm text-text bg-surface rounded-lg px-3 py-1.5">
                <span className="flex-1 truncate">{file.name}</span>
                <span className="text-xs text-text-muted shrink-0">{(file.size / 1024).toFixed(0)} KB</span>
                <button
                  onClick={() => handleRemoveFile(i)}
                  className="text-text-muted hover:text-red-500 text-xs cursor-pointer border-0 bg-transparent p-0"
                >✕</button>
              </div>
            ))}
          </div>
        )}

        <details className="mt-3 shrink-0">
          <summary className="text-xs text-text-muted cursor-pointer select-none">服务器路径（高级）</summary>
          <textarea
            value={paths}
            onChange={(e) => setPaths(e.target.value)}
            placeholder="输入服务器上的文档路径&#10;例如：/app/samples/"
            rows={2}
            className="w-full mt-2 rounded-lg border border-border px-3 py-2 text-sm text-text placeholder:text-text-muted focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary resize-none"
          />
        </details>

        {error && <p className="text-sm text-red-600 mt-2 shrink-0">⚠️ {error}</p>}

        {jobIds.length > 0 && (
          <div className="mt-3 p-3 bg-surface rounded-lg text-sm shrink-0 max-h-28 overflow-y-auto">
            {jobIds.map((id) => {
              const s = jobStatuses[id] ?? "pending";
              return (
                <p key={id} className="text-text text-xs">
                  {id.slice(0, 8)}... {s === "completed" ? "✅" : s === "failed" ? "❌" : "⏳"}
                </p>
              );
            })}
          </div>
        )}

        <button
          onClick={handleUpload}
          disabled={loading || (!files.length && !paths.trim())}
          className="w-full mt-4 px-4 py-2 bg-primary text-white text-sm font-medium rounded-lg hover:bg-primary-light disabled:opacity-40 transition-colors cursor-pointer border-0 shrink-0"
        >
          {loading ? "提交中..." : files.length ? `上传 ${files.length} 个文件` : "开始导入"}
        </button>
      </div>
    </div>
  );
}
