/** 各业务模块 API */
import { api } from "./client";
import type {
  AuthResult,
  Conversation,
  ConversationDetail,
  DiagnoseOut,
  FileOut,
  KBDocument,
  Message,
  Page,
  SearchResponse,
  User,
} from "../types";

export const authApi = {
  loginByPassword: (username: string, password: string) =>
    api.post<AuthResult>("/auth/login/password", { username, password }),
  me: () => api.get<User>("/auth/me"),
};

export const fileApi = {
  upload: (files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    return api.post<{ images: FileOut[] }>("/files/upload", form);
  },
};

export const diagnoseApi = {
  create: (imageIds: number[], userInput: string) =>
    api.post<DiagnoseOut>("/diagnose", { image_ids: imageIds, user_input: userInput }),
  get: (id: number) => api.get<DiagnoseOut>(`/diagnose/${id}`),
  list: (page = 1, pageSize = 20) =>
    api.get<Page<DiagnoseOut>>("/diagnose", { page, page_size: pageSize }),
  feedback: (id: number, feedback: "helpful" | "not_helpful") =>
    api.post<DiagnoseOut>(`/diagnose/${id}/feedback`, { feedback }),
};

export const kbApi = {
  list: (page = 1, pageSize = 20) =>
    api.get<Page<KBDocument>>("/kb/documents", { page, page_size: pageSize }),
  ingest: (payload: {
    title: string;
    doc_type: string;
    content: string;
    brand?: string | null;
    model?: string | null;
  }) => api.post<KBDocument>("/kb/documents", payload),
  remove: (id: number) => api.delete<null>(`/kb/documents/${id}`),
  search: (payload: {
    query: string;
    fault_code?: string | null;
    brand?: string | null;
    model?: string | null;
    top_k?: number;
  }) => api.post<SearchResponse>("/kb/search", payload),
};

export const conversationApi = {
  create: () => api.post<Conversation>("/conversations", {}),
  list: (page = 1, pageSize = 20) =>
    api.get<Page<Conversation>>("/conversations", { page, page_size: pageSize }),
  get: (id: number) => api.get<ConversationDetail>(`/conversations/${id}`),
  send: (id: number, content: string) =>
    api.post<Message>(`/conversations/${id}/messages`, { content }),
};
