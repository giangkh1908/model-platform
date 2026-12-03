// Giao diện riêng của từng loại fine-tune. Phần chung (chọn file, dữ liệu, tham số, biểu đồ, hàng đợi, build) không cần sửa.
// Thêm loại mới: viết một module cài đặt interface TaskUI (như decider.tsx, chat.tsx) rồi đăng ký vào TASK_UI.
import type { ComponentType } from "react";
import type { BuildRefs, BuildRow, BuildSpec, BuildStats, EvalReportData } from "../types/api.ts";
import * as chat from "./chat.tsx";
import * as decider from "./decider.tsx";

/** Các khoá riêng của loại trong body tạo build (task.spec_ref_keys) và lý do chưa tạo được ("" = đủ). */
export interface BuildSpecState {
  body: Record<string, unknown>;
  problem: string;
}

export interface BuildSpecFormProps {
  /** Lựa chọn của build cũ khi "Tạo phiên bản mới"; undefined = form trống. */
  initial: BuildRefs | undefined;
  onChange: (state: BuildSpecState) => void;
}

export interface TaskUI {
  /** Đoạn giải thích đầu form tạo build. */
  buildIntro: string;
  /** Ghi chú dưới các dòng ví dụ của build (tuỳ chọn). */
  examplesNote?: string;
  /** Phần của form build riêng của loại (vd. chọn prompt). */
  BuildSpecForm: ComponentType<BuildSpecFormProps>;
  /** Thống kê riêng của loại, hiện thêm dưới thống kê chung. */
  BuildStatsExtra: ComponentType<{ stats: BuildStats }>;
  /** Một dòng ví dụ của build. */
  ExampleRow: ComponentType<{ row: BuildRow; spec: BuildSpec }>;
  /** Báo cáo eval golden nhiều model (report.json của runtime): xếp hạng, chi tiết. */
  EvalReport: ComponentType<{ report: EvalReportData }>;
}

export const TASK_UI: Record<string, TaskUI> = {
  decider: decider satisfies TaskUI,
  chat_sft: chat satisfies TaskUI,
};

export function taskUiOf(taskId: string): TaskUI | null {
  return TASK_UI[taskId] ?? null;
}
