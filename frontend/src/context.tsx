import { createContext, useContext, useState, useEffect, type ReactNode } from "react";
import type { Conversation } from "./types";
import { listConversations, createConversation } from "./api";

interface ConversationContextValue {
  conversations: Conversation[];
  refresh: () => Promise<void>;
  createAndSelect: (title: string) => Promise<Conversation>;
}

const ConversationContext = createContext<ConversationContextValue | null>(null);

export function ConversationProvider({ children }: { children: ReactNode }) {
  const [conversations, setConversations] = useState<Conversation[]>([]);

  const refresh = async () => {
    try {
      setConversations(await listConversations());
    } catch {}
  };

  const createAndSelect = async (title: string) => {
    const conv = await createConversation(title);
    setConversations((prev) => [conv, ...prev]);
    return conv;
  };

  useEffect(() => {
    refresh();
  }, []);

  return (
    <ConversationContext.Provider value={{ conversations, refresh, createAndSelect }}>
      {children}
    </ConversationContext.Provider>
  );
}

export function useConversations() {
  const ctx = useContext(ConversationContext);
  if (!ctx) throw new Error("useConversations must be used within ConversationProvider");
  return ctx;
}
