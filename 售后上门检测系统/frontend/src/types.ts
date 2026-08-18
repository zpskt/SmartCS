/** 与后端 schemas 对齐的类型定义 */

export interface User {
  id: number;
  phone: string;
  username?: string | null;
  name: string;
  role: string;
}

export interface TokenPair {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
}

export interface AuthResult {
  user: User;
  tokens: TokenPair;
}

export interface Page<T> {
  items: T[];
  total: number;
  page: number;
  page_size: number;
}

// ---------- 文件 ----------
export interface FileOut {
  id: number;
  url: string;
  file_name: string;
  size_bytes: number;
  mime_type: string;
}

// ---------- 诊断 ----------
export interface OCRLine {
  text: string;
  confidence: number;
  bbox?: number[] | null;
}

export interface OCRResult {
  raw_text: string;
  fault_code?: string | null;
  candidates: string[];
  confidence: number;
  lines: OCRLine[];
}

export interface Part {
  name: string;
  code?: string | null;
  confidence: number;
  bbox?: number[] | null;
}

export interface RecognitionResult {
  device_type?: string | null;
  brand?: string | null;
  model?: string | null;
  parts: Part[];
}

export interface Cause {
  cause: string;
  probability?: "high" | "medium" | "low" | null;
  evidence?: string | null;
}

export interface Step {
  step: number;
  action: string;
  note?: string | null;
}

export interface RequiredPart {
  name: string;
  code?: string | null;
  need_replace: boolean;
}

export interface Reference {
  doc_id?: number | null;
  title: string;
  page?: number | null;
}

export interface DiagnosisReport {
  fault_summary: string;
  fault_code?: string | null;
  possible_causes: Cause[];
  steps: Step[];
  parts: RequiredPart[];
  references: Reference[];
  questions: string[];
  confidence: "high" | "medium" | "low" | "unknown";
  disclaimer: string;
}

export interface DiagnoseOut {
  diagnosis_id: number;
  status: "pending" | "running" | "done" | "failed";
  fault_code?: string | null;
  ocr_result?: OCRResult | null;
  recognition?: RecognitionResult | null;
  report?: DiagnosisReport | null;
  error_message?: string | null;
  feedback?: string | null;
  created_at?: string | null;
}

// ---------- 知识库 ----------
export interface KBDocument {
  id: number;
  title: string;
  doc_type: string;
  status: string;
  chunk_count: number;
  brand?: string | null;
  model?: string | null;
  created_at?: string | null;
}

export interface SearchHit {
  doc_id: number;
  doc_title: string;
  chunk_index: number;
  content: string;
  score: number;
  metadata?: Record<string, unknown> | null;
}

export interface SearchResponse {
  query: string;
  hits: SearchHit[];
}

// ---------- 对话 ----------
export interface Conversation {
  id: number;
  status: string;
  diagnosis_id?: number | null;
  created_at?: string | null;
}

export interface Message {
  id: number;
  role: "user" | "assistant" | "tool";
  content: string;
  created_at?: string | null;
}

export interface ConversationDetail extends Conversation {
  messages: Message[];
}
