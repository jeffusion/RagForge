import { useState, useEffect, useCallback, useRef } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import type { AskResponse, Citation } from "../types";
import { askQuestionStream, getMessages } from "../api";
import {
  ChatMessage,
  ChatInput,
  MessageList,
  LoadingIndicator,
  ErrorMessage,
  CitationPanel,
} from "../components/Chat";
import { useConversations } from "../context.tsx";

interface DisplayMessage {
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
}

export function ChatPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const initialConvId = searchParams.get("convId");

  const { refresh: refreshConversations, createAndSelect } = useConversations();

  const [messages, setMessages] = useState<DisplayMessage[]>([]);
  const [activeConvId, setActiveConvId] = useState<string | null>(initialConvId);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [lastMetadata, setLastMetadata] = useState<AskResponse["metadata"] | null>(null);

  useEffect(() => {
    if (initialConvId) {
      getMessages(initialConvId)
        .then((msgs) =>
          setMessages(
            msgs
              .filter((m) => m.role === "user" || m.role === "assistant")
              .map((m) => ({
                role: m.role as "user" | "assistant",
                content: m.content,
                citations: m.citations,
              }))
          )
        )
        .catch(() => setError("加载对话历史失败"));
    }
  }, [initialConvId]);

  const streamVersionRef = useRef(0);

  const handleSend = useCallback(
    async (question: string) => {
      const version = ++streamVersionRef.current;
      setMessages((prev) => [...prev, { role: "user", content: question }]);
      setLoading(true);
      setError(null);
      setLastMetadata(null);

      let convId = activeConvId;
      if (!convId) {
        try {
          const conv = await createAndSelect(question.slice(0, 50));
          convId = conv.id;
          setActiveConvId(convId);
        } catch { /* continue without conversation persistence */ }
      }

      let accumulated = "";
      setMessages((prev) => [...prev, { role: "assistant", content: "", citations: [] }]);

      try {
        await askQuestionStream(
          { question, conversation_id: convId ?? undefined },
          {
            onContent: (text) => {
              if (streamVersionRef.current !== version) return;
              accumulated += text;
              setMessages((prev) => {
                const updated = [...prev];
                updated[updated.length - 1] = { role: "assistant", content: accumulated, citations: [] };
                return updated;
              });
            },
            onMetadata: (metadata) => {
              if (streamVersionRef.current !== version) return;
              setLastMetadata(metadata);
            },
            onCitations: (citations) => {
              if (streamVersionRef.current !== version) return;
              setMessages((prev) => {
                const updated = [...prev];
                updated[updated.length - 1] = { role: "assistant", content: accumulated, citations };
                return updated;
              });
            },
            onError: (message) => {
              if (streamVersionRef.current !== version) return;
              setError(message);
            },
            onDone: () => {
              if (streamVersionRef.current !== version) return;
              void refreshConversations();
            },
          }
        );
      } catch (e: unknown) {
        if (streamVersionRef.current !== version) return;
        setError(e instanceof Error ? e.message : "请求失败，请重试");
      } finally {
        if (streamVersionRef.current === version) setLoading(false);
      }
    },
    [activeConvId, createAndSelect, refreshConversations]
  );

  return (
    <div className="flex-1 flex flex-col relative">
      <div className="h-12 flex items-center justify-between px-4 border-b border-border bg-white shrink-0">
        <h1 className="text-sm font-semibold text-text">RagForge</h1>
        {lastMetadata && (
          <span className="text-xs text-text-muted">
            {lastMetadata.retrieval_methods.join(" → ")} · {lastMetadata.processing_time_ms}ms · {lastMetadata.chunk_count} chunks
          </span>
        )}
      </div>

      <MessageList>
        {messages.map((msg, i) => (
          <ChatMessage
            key={i}
            role={msg.role}
            content={msg.content}
            citations={msg.citations}
            onCitationClick={setActiveCitation}
          />
        ))}
        {loading && <LoadingIndicator />}
        {error && <ErrorMessage message={error} />}
        {messages.length === 0 && !loading && (
          <div className="flex items-center justify-center h-full text-text-muted text-sm">
            <div className="text-center">
              <p className="text-2xl mb-2">🔧</p>
              <p>输入网络运维问题开始提问</p>
              <p className="text-xs mt-1">支持 OSPF、BGP、Linux、RFC 等运维知识查询</p>
            </div>
          </div>
        )}
      </MessageList>

      <ChatInput onSend={handleSend} disabled={loading} />

      {activeCitation && (
        <CitationPanel
          citation={activeCitation}
          onClose={() => setActiveCitation(null)}
          onViewDocument={() => {
            const docId = activeCitation.document_id;
            setActiveCitation(null);
            if (docId) {
              navigate(`/knowledge?docId=${docId}`);
            } else {
              navigate("/knowledge");
            }
          }}
        />
      )}
    </div>
  );
}
