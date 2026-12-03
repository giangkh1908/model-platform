// Hàm thuần cho mẫu hội thoại (sample_kind "chat"): nhận dạng và rút gọn để hiện trong bảng.
import type { ChatMessage } from "../types/api.ts";

export function isChatMessages(value: unknown): value is ChatMessage[] {
  return Array.isArray(value) && value.length > 0 && value.every((m) => typeof m === "object" && m !== null && "role" in m && "content" in m);
}

const PREVIEW_CHARS = 140;

export function clip(text: string, max = PREVIEW_CHARS): string {
  if (text.length <= max) return text;
  return `${text.slice(0, max)}…`;
}

/** Một dòng bảng gọn cho một hội thoại: số lượt, system, câu user đầu, câu trả lời cuối. */
export function compactChat(messages: ChatMessage[]): Record<string, string> {
  const system = messages.find((m) => m.role === "system");
  const firstUser = messages.find((m) => m.role === "user");
  const last = messages[messages.length - 1];
  return {
    "Số lượt": String(messages.filter((m) => m.role === "assistant").length),
    System: system ? clip(system.content, 60) : "",
    "Câu user đầu": clip(firstUser?.content ?? ""),
    "Câu trả lời cuối": clip(last.role === "assistant" ? last.content : ""),
  };
}
