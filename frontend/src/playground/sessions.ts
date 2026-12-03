// Phiên chat: mỗi cuộc trò chuyện là một phiên riêng, lưu trong localStorage của trình duyệt.
import { STORAGE_KEYS } from "../config/app.ts";
import { loadLocal, saveLocal } from "../lib/browser.ts";

export interface ChatStats {
  ms: number;
  ttft: number | null;
  tokens: number;
  tps: number | null;
  stopped: boolean;
}

export interface ChatMessage {
  role: "user" | "assistant" | "system";
  content: string;
  reasoning?: string;
  stats?: ChatStats;
  finish?: string;
  error?: string;
}

export interface ChatSession {
  id: string;
  /** Model trả lời lượt gần nhất. */
  modelId: string;
  createdAt: number;
  updatedAt: number;
  messages: ChatMessage[];
}

const TITLE_LENGTH = 48;
// Bản cũ lưu một hội thoại cho mỗi model ở khoá "chat:<model>".
const LEGACY_PREFIX = "chat:";

export function newSession(modelId: string, messages: ChatMessage[]): ChatSession {
  const now = Date.now();
  return { id: crypto.randomUUID(), modelId, createdAt: now, updatedAt: now, messages };
}

/** Tên phiên: câu hỏi đầu tiên, cắt ngắn. */
export function sessionTitle(session: ChatSession): string {
  const first = session.messages.find((m) => m.role === "user")?.content.trim() ?? "";
  if (!first) return "Cuộc trò chuyện mới";
  if (first.length <= TITLE_LENGTH) return first;
  return `${first.slice(0, TITLE_LENGTH)}…`;
}

/** Mới nhất lên đầu. */
export function sortSessions(sessions: ChatSession[]): ChatSession[] {
  return sessions.slice().sort((a, b) => b.updatedAt - a.updatedAt);
}

function legacyKeys(): string[] {
  try {
    return Object.keys(localStorage).filter((key) => key.startsWith(LEGACY_PREFIX) && key !== STORAGE_KEYS.chatParams);
  } catch {
    return [];
  }
}

function migrateLegacy(): ChatSession[] {
  const sessions: ChatSession[] = [];
  for (const key of legacyKeys()) {
    const messages = loadLocal<ChatMessage[]>(key, []);
    if (Array.isArray(messages) && messages.length) sessions.push(newSession(key.slice(LEGACY_PREFIX.length), messages));
    localStorage.removeItem(key);
  }
  return sessions;
}

export function loadSessions(): ChatSession[] {
  const stored = loadLocal<ChatSession[] | null>(STORAGE_KEYS.chatSessions, null);
  if (stored) return stored;
  const migrated = migrateLegacy();
  saveSessions(migrated);
  return migrated;
}

export function saveSessions(sessions: ChatSession[]): void {
  saveLocal(STORAGE_KEYS.chatSessions, sessions);
}
