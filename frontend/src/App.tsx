import { BrowserRouter, Routes, Route, useLocation, useNavigate } from "react-router-dom";
import { ChatPage } from "./pages/ChatPage";
import { KnowledgePage } from "./pages/KnowledgePage";
import { Sidebar, IngestPanel } from "./components/Sidebar";
import { ConversationProvider, useConversations } from "./context.tsx";
import { useState } from "react";

type Tab = "chat" | "knowledge";

function AppLayout() {
  const location = useLocation();
  const navigate = useNavigate();
  const { conversations } = useConversations();
  const [showIngest, setShowIngest] = useState(false);

  const tab: Tab = location.pathname.startsWith("/knowledge") ? "knowledge" : "chat";

  return (
    <div className="flex h-screen bg-surface overflow-hidden">
      <Sidebar
        tab={tab}
        conversations={conversations}
        onTabChange={(next) => navigate(next === "chat" ? "/chat" : "/knowledge")}
        onSelectConversation={(id) => navigate(`/chat?convId=${id}`)}
        onNewChat={() => navigate("/chat")}
        onShowIngest={() => setShowIngest(true)}
        onSelectDocument={(id) => navigate(`/knowledge?docId=${id}`)}
      />
      <Routes>
        <Route path="/chat" element={<ChatPage />} />
        <Route path="/knowledge" element={<KnowledgePage />} />
        <Route path="*" element={<ChatPage />} />
      </Routes>
      {showIngest && <IngestPanel onClose={() => setShowIngest(false)} />}
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <ConversationProvider>
        <AppLayout />
      </ConversationProvider>
    </BrowserRouter>
  );
}
