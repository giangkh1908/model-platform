// Thử model đang chạy: chat, decider, embedding, rerank.
import type { DecideResponse, EmbedResponse, RerankResponse } from "../types/api.ts";
import { request, requestStream } from "./client.ts";

/** Chat dạng luồng SSE (OpenAI-compatible): trả về Response để đọc dần. */
/** `body.model`: id model đích (bỏ trống thì backend lấy model duy nhất đang chạy). */
export function chatStream(body: Record<string, unknown>, abortSignal: AbortSignal): Promise<Response> {
  return requestStream("/api/chat/stream", { body, signal: abortSignal });
}

/** Model ra quyết định (decider-ai): /v1/systemone. */
export function ask(model: string, state: unknown, questions: Record<string, unknown>): Promise<DecideResponse> {
  return request("/api/ask", { body: { model, state, questions } });
}

export function embed(model: string, input: string[]): Promise<EmbedResponse> {
  return request("/api/embed", { body: { model, input } });
}

export function rerank(model: string, queryText: string, documents: string[]): Promise<RerankResponse> {
  return request("/api/rerank", { body: { model, query: queryText, documents } });
}
