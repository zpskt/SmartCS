import { Navigate, Route, Routes } from "react-router-dom";
import AppLayout from "./components/AppLayout";
import RequireAuth from "./auth/RequireAuth";
import LoginPage from "./pages/LoginPage";
import DiagnosePage from "./pages/DiagnosePage";
import KnowledgePage from "./pages/KnowledgePage";
import RecordsPage from "./pages/RecordsPage";
import ChatPage from "./pages/ChatPage";
import AboutPage from "./pages/AboutPage";

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        element={
          <RequireAuth>
            <AppLayout />
          </RequireAuth>
        }
      >
        <Route path="/" element={<DiagnosePage />} />
        <Route path="/kb" element={<KnowledgePage />} />
        <Route path="/records" element={<RecordsPage />} />
        <Route path="/chat" element={<ChatPage />} />
        <Route path="/about" element={<AboutPage />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
