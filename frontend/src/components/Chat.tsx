import React, { useState, useRef, useEffect } from "react";
import type { Citation } from "../types";

interface ChatMessageProps {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  onCitationClick?: (citation: Citation) => void;
}

export function ChatMessage({ role, content, citations, onCitationClick }: ChatMessageProps) {
  const isUser = role === "user";

  const renderContent = (text: string) => {
    if (isUser || !citations?.length) return text;

    const parts: (string | React.ReactNode)[] = [];
    let lastIndex = 0;
    const regex = /\[ref_(\d+)\]/g;
    let match: RegExpExecArray | null;

    while ((match = regex.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parts.push(text.slice(lastIndex, match.index));
      }
      const refIndex = parseInt(match[1], 10) - 1;
      const citation = citations[refIndex];
      if (citation) {
        parts.push(
          <button
            key={match.index}
            onClick={() => onCitationClick?.(citation)}
            className="inline-flex items-center px-1 py-0.5 mx-0.5 text-xs font-medium text-citation bg-blue-50 hover:bg-blue-100 rounded transition-colors cursor-pointer border-0 p-0"
            title={`${citation.source_doc} §${citation.chunk_index}`}
          >
            [{match[1]}]
          </button>
        );
      } else {
        parts.push(match[0]);
      }
      lastIndex = match.index + match[0].length;
    }

    if (lastIndex < text.length) {
      parts.push(text.slice(lastIndex));
    }

    return parts.length > 0 ? parts : text;
  };

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"} mb-4`}>
      <div
        className={`max-w-[80%] px-4 py-3 rounded-xl text-sm leading-relaxed whitespace-pre-wrap ${
          isUser
            ? "bg-user-bubble text-white rounded-br-sm"
            : "bg-assistant-bubble text-text border border-border rounded-bl-sm shadow-sm"
        }`}
      >
        {renderContent(content)}
      </div>
    </div>
  );
}

interface ChatInputProps {
  onSend: (question: string) => void;
  disabled?: boolean;
}

export function ChatInput({ onSend, disabled }: ChatInputProps) {
  const [input, setInput] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const handleSubmit = () => {
    const trimmed = input.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setInput("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleInput = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setInput(e.target.value);
    const el = e.target;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 120) + "px";
  };

  return (
    <div className="flex items-end gap-2 p-4 border-t border-border bg-white">
      <textarea
        ref={textareaRef}
        value={input}
        onChange={handleInput}
        onKeyDown={handleKeyDown}
        placeholder="输入网络运维问题..."
        disabled={disabled}
        rows={1}
        className="flex-1 resize-none rounded-lg border border-border px-4 py-2.5 text-sm text-text placeholder:text-text-muted focus:outline-none focus:ring-2 focus:ring-primary/20 focus:border-primary transition-colors"
      />
      <button
        onClick={handleSubmit}
        disabled={disabled || !input.trim()}
        className="shrink-0 px-4 py-2.5 bg-primary text-white text-sm font-medium rounded-lg hover:bg-primary-light disabled:opacity-40 disabled:cursor-not-allowed transition-colors"
      >
        发送
      </button>
    </div>
  );
}

interface CitationPanelProps {
  citation: Citation | null;
  onClose: () => void;
  onViewDocument?: (chunkId: number) => void;
}

export function CitationPanel({ citation, onClose, onViewDocument }: CitationPanelProps) {
  if (!citation) return null;

  return (
    <div className="absolute right-0 top-0 bottom-0 w-80 bg-white border-l border-border shadow-lg flex flex-col">
      <div className="flex items-center justify-between px-4 py-3 border-b border-border shrink-0">
        <h3 className="text-sm font-semibold text-text">引用详情</h3>
        <button
          onClick={onClose}
          className="text-text-muted hover:text-text text-lg leading-none cursor-pointer border-0 bg-transparent p-0"
        >
          ×
        </button>
      </div>
      <div className="flex-1 overflow-y-auto p-4 space-y-3">
        <div>
          <span className="text-xs text-text-muted">文档来源</span>
          <p className="text-sm font-medium text-text mt-0.5 break-all">{citation.source_doc}</p>
        </div>
        {citation.section_path && (
          <div>
            <span className="text-xs text-text-muted">章节路径</span>
            <p className="text-sm text-text mt-0.5 break-all">{citation.section_path}</p>
          </div>
        )}
        <div className="flex items-center gap-4">
          {citation.chunk_index != null && (
            <div>
              <span className="text-xs text-text-muted">段落编号</span>
              <p className="text-sm font-medium text-text mt-0.5">§{citation.chunk_index}</p>
            </div>
          )}
          {citation.score != null && (
            <div>
              <span className="text-xs text-text-muted">相关度</span>
              <p className="text-sm font-medium text-text mt-0.5">{citation.score.toFixed(4)}</p>
            </div>
          )}
        </div>
        {citation.content_preview && (
          <div>
            <span className="text-xs text-text-muted">内容预览</span>
            <p className="text-sm text-text mt-1 leading-relaxed bg-slate-50 rounded-lg p-3 border border-border">
              {citation.content_preview}…
            </p>
          </div>
        )}
        {onViewDocument && (
          <button
            onClick={() => onViewDocument(citation.chunk_id)}
            className="w-full mt-2 px-3 py-2 text-sm font-medium text-primary bg-primary/5 hover:bg-primary/10 rounded-lg transition-colors cursor-pointer border border-primary/20"
          >
            查看文档详情 →
          </button>
        )}
      </div>
    </div>
  );
}

interface MessageListProps {
  children: React.ReactNode;
}

export function MessageList({ children }: MessageListProps) {
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [children]);

  return (
    <div className="flex-1 overflow-y-auto p-4 bg-surface">
      {children}
      <div ref={endRef} />
    </div>
  );
}

export function LoadingIndicator() {
  return (
    <div className="flex justify-start mb-4">
      <div className="bg-assistant-bubble border border-border rounded-xl rounded-bl-sm px-4 py-3 text-sm text-text-muted shadow-sm">
        <span className="inline-flex gap-1">
          <span className="animate-bounce" style={{ animationDelay: "0ms" }}>●</span>
          <span className="animate-bounce" style={{ animationDelay: "150ms" }}>●</span>
          <span className="animate-bounce" style={{ animationDelay: "300ms" }}>●</span>
        </span>
        <span className="ml-2">思考中...</span>
      </div>
    </div>
  );
}

export function ErrorMessage({ message }: { message: string }) {
  return (
    <div className="flex justify-start mb-4">
      <div className="bg-red-50 border border-red-200 rounded-xl px-4 py-3 text-sm text-red-700">
        ⚠️ {message}
      </div>
    </div>
  );
}
