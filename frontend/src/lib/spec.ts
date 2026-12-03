// Hiển thị spec_title của build: backend trả {nhãn: "<tên>@v<N>, ..."}; decider dùng khoá viết thường.
import type { SpecTitle } from "../types/api.ts";

const LABELS: Record<string, string> = { system: "System", intents: "Intent", gates: "Gate" };

/** Các cặp [nhãn hiển thị, danh sách tham chiếu] không rỗng. */
export function specEntries(title: SpecTitle): [string, string][] {
  return Object.entries(title)
    .filter(([, refs]) => Boolean(refs))
    .map(([key, refs]): [string, string] => [LABELS[key] ?? key, refs]);
}
