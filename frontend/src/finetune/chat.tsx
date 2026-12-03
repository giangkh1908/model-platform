// Giao diện riêng của loại fine-tune "chat_sft" (hội thoại nhiều lượt): cài đặt interface TaskUI (finetune/tasks.ts).
import { useEffect, useState } from "react";
import { listPrompts } from "../api/prompts.ts";
import { listTasks, renderChat } from "../api/finetune.ts";
import { Chip, Field, Spinner } from "../components/ui.tsx";
import { LIST_POLL_MS, STORAGE_KEYS } from "../config/app.ts";
import { loadLocal, saveLocal } from "../lib/browser.ts";
import { clip } from "../lib/chat.ts";
import { formatMetric } from "../lib/format.ts";
import { splitByRanges } from "../lib/render.ts";
import type { BuildRow, BuildSpec, BuildStats, ChatEvalRow, ChatMessage, ChatModelResult, ChatRow, EvalReportData, PromptRef, RenderedChat } from "../types/api.ts";
import { Tile, useList } from "./common.tsx";
import { PromptPicker } from "./PromptPicker.tsx";
import type { BuildSpecFormProps } from "./tasks.ts";

export const buildIntro =
  "Mỗi mẫu là một hội thoại user / assistant; model học cách trả lời của assistant. System prompt chung là tuỳ chọn: chọn thì nó được chèn " +
  "vào đầu mọi hội thoại chưa có system riêng (build ghi lại số phiên bản đã dùng).";

export const examplesNote = "Phần assistant là phần model học (tính loss); system và user chỉ là ngữ cảnh.";

/** Chọn system prompt chung (tuỳ chọn); trả khoá system (PromptRef hoặc null) cho body tạo build. */
export function BuildSpecForm({ initial, onChange }: BuildSpecFormProps) {
  const [system, setSystem] = useState<PromptRef | null>(initial?.system ?? null);
  const { items } = useList(() => listPrompts("system"), LIST_POLL_MS);
  useEffect(() => {
    onChange({ body: { system }, problem: "" });
    // onChange của cha là setState ổn định.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [system]);

  if (!items) return <span className="small muted">Đang tải prompt…</span>;
  return (
    <>
      <div className="subhead">1. System chung (không bắt buộc)</div>
      {items.length === 0 && <span className="small muted">Chưa có system nào: tạo ở mục Prompt, hoặc để trống nếu dữ liệu đã có system riêng.</span>}
      <PromptPicker items={items} value={system} placeholder="Không có system chung" onChange={setSystem} />
    </>
  );
}

export function BuildStatsExtra({ stats }: { stats: BuildStats }) {
  if (stats.avg_turns === undefined && stats.with_system === undefined) return null;
  return (
    <div className="tiles">
      {stats.avg_turns !== undefined && <Tile label="Lượt trả lời TB" value={formatMetric(stats.avg_turns)} sub="assistant mỗi hội thoại" />}
      {stats.with_system !== undefined && <Tile label="Có system" value={stats.with_system} sub="hội thoại" />}
    </div>
  );
}

const ROLE_LABEL: Record<ChatMessage["role"], string> = { system: "System", user: "User", assistant: "Assistant" };

function Convo({ messages }: { messages: ChatMessage[] }) {
  return (
    <div className="convo">
      {messages.map((m, i) => (
        <div key={i} className={`convo-msg ${m.role}`}>
          <span className="convo-role">
            {ROLE_LABEL[m.role]}
            {m.role === "assistant" && " · model học"}
          </span>
          <div className="convo-text">{m.content}</div>
        </div>
      ))}
    </div>
  );
}

function isChatRow(row: BuildRow): row is ChatRow {
  return "messages" in row;
}

type LearnMode = "learned" | "last_only";

function ModelView({ messages }: { messages: ChatMessage[] }) {
  const { items: tasks } = useList(listTasks, LIST_POLL_MS);
  const bases = tasks?.find((t) => t.id === "chat_sft")?.base_models ?? [];
  const saved = loadLocal<string>(STORAGE_KEYS.renderModel, "");
  const [model, setModel] = useState(saved);
  const [mode, setMode] = useState<LearnMode>("learned");
  const [result, setResult] = useState<RenderedChat | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const chosen = bases.includes(model) ? model : (bases[0] ?? "");
  const key = JSON.stringify(messages);

  useEffect(() => {
    if (!chosen) return undefined;
    let alive = true;
    setLoading(true);
    setError("");
    renderChat(chosen, JSON.parse(key) as ChatMessage[])
      .then((r) => alive && setResult(r))
      .catch((e) => alive && setError(e instanceof Error ? e.message : String(e)))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [chosen, key]);

  if (!tasks) return <Spinner />;
  if (!bases.length) return <span className="small muted">Chưa có model gốc nào để xem: tải một model chat ở mục Model.</span>;

  function pick(id: string) {
    setModel(id);
    saveLocal(STORAGE_KEYS.renderModel, id);
  }

  return (
    <div className="stack">
      <div className="row wrap">
        <Field label="Model">
          <select value={chosen} onChange={(e) => pick(e.target.value)}>
            {bases.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </select>
        </Field>
        <Field label="Train trên">
          <select value={mode} onChange={(e) => setMode(e.target.value === "last_only" ? "last_only" : "learned")}>
            <option value="learned">all_assistant</option>
            <option value="last_only">last_assistant</option>
          </select>
        </Field>
        {loading && <Spinner />}
      </div>
      {error && <div className="notice bad">{error}</div>}
      {result && !error && (
        <pre className="code render-text">
          {splitByRanges(result.text, result[mode]).map((seg, i) =>
            seg.marked ? (
              <mark key={i} className="learned">
                {seg.text}
              </mark>
            ) : (
              <span key={i}>{seg.text}</span>
            ),
          )}
        </pre>
      )}
      <span className="small muted">Phần tô màu = phần model học (tính loss). Chế độ last_assistant chỉ học đoạn cuối.</span>
    </div>
  );
}

export function ExampleRow({ row }: { row: BuildRow; spec: BuildSpec }) {
  const [modelView, setModelView] = useState(false);
  if (!isChatRow(row)) return null;
  return (
    <div className="stack">
      <label className="check small">
        <input type="checkbox" checked={modelView} onChange={(e) => setModelView(e.target.checked)} />
        Dạng model nhìn thấy
      </label>
      {modelView ? <ModelView messages={row.messages} /> : <Convo messages={row.messages} />}
    </div>
  );
}

// ---------------------------------------------------------------- eval

const ROWS_STEP = 20;

function ranked(models: ChatModelResult[]): ChatModelResult[] {
  return [...models].sort((a, b) => b.summary.rouge_l - a.summary.rouge_l);
}

function KindChip({ kind }: { kind: ChatModelResult["kind"] }) {
  if (kind === "base") return <Chip>model gốc</Chip>;
  return <Chip kind="ok">adapter</Chip>;
}

function Leaderboard({ models }: { models: ChatModelResult[] }) {
  return (
    <div className="table-scroll">
      <table className="data">
        <thead>
          <tr>
            <th>#</th>
            <th>Model</th>
            <th>Loại</th>
            <th className="num" title="F1 theo dãy từ chung dài nhất giữa câu sinh và đáp án mẫu (chữ thường, bỏ dấu câu)">
              ROUGE-L
            </th>
            <th className="num" title="Tỉ lệ câu khớp đáp án mẫu sau khi chuẩn hoá">
              Exact
            </th>
            <th className="num">Số từ TB</th>
            <th className="num" title="Câu golden có y hệt trong dữ liệu train">
              Leaked
            </th>
          </tr>
        </thead>
        <tbody>
          {models.map((m, i) => (
            <tr key={m.key}>
              <td className="rank">{i + 1}</td>
              <td>
                <b>{m.name}</b>
              </td>
              <td>
                <KindChip kind={m.kind} />
              </td>
              <td className="num strong">{formatMetric(m.summary.rouge_l, "%")}</td>
              <td className="num">{formatMetric(m.summary.exact, "%")}</td>
              <td className="num">{formatMetric(m.summary.avg_words)}</td>
              <td className="num">{m.leaked}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function lastUser(prompt: ChatMessage[]): string {
  for (let i = prompt.length - 1; i >= 0; i--) {
    if (prompt[i].role === "user") return prompt[i].content;
  }
  return "";
}

function rowMatches(row: ChatEvalRow, needle: string): boolean {
  const haystack = [...row.prompt.map((m) => m.content), row.reference, ...Object.values(row.outputs)].join("\n").toLowerCase();
  return haystack.includes(needle);
}

function AnswerRows({ models, rows }: { models: ChatModelResult[]; rows: ChatEvalRow[] }) {
  const [query, setQuery] = useState("");
  const [shown, setShown] = useState(ROWS_STEP);
  const needle = query.trim().toLowerCase();
  const matched = needle ? rows.filter((r) => rowMatches(r, needle)) : rows;
  const visible = matched.slice(0, shown);

  return (
    <div className="stack">
      <div className="row wrap">
        <input
          type="search"
          value={query}
          placeholder="Tìm trong câu hỏi, đáp án mẫu, câu trả lời…"
          onChange={(e) => {
            setQuery(e.target.value);
            setShown(ROWS_STEP);
          }}
        />
        <span className="small muted">
          {matched.length}/{rows.length} câu
        </span>
      </div>
      <div className="table-scroll">
        <table className="data">
          <thead>
            <tr>
              <th>Câu hỏi</th>
              <th>Đáp án mẫu</th>
              {models.map((m) => (
                <th key={m.key}>{m.name}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {visible.map((r, i) => (
              <tr key={i}>
                <td className="text">
                  {clip(lastUser(r.prompt), 300)}
                  {r.prompt.length > 1 && (
                    <details>
                      <summary className="small muted">Cả hội thoại ({r.prompt.length} tin)</summary>
                      <Convo messages={r.prompt} />
                    </details>
                  )}
                </td>
                <td className="text">{r.reference}</td>
                {models.map((m) => {
                  const score = r.scores[m.key];
                  return (
                    <td key={m.key} className="text">
                      {r.outputs[m.key] ?? ""}
                      {score && (
                        <div className="small muted">
                          ROUGE-L {formatMetric(score.rouge_l, "%")}
                          {score.exact ? " · khớp" : ""}
                        </div>
                      )}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {matched.length > shown && (
        <div>
          <button type="button" className="btn sm" onClick={() => setShown(shown + ROWS_STEP)}>
            Xem thêm {Math.min(ROWS_STEP, matched.length - shown)} câu
          </button>
        </div>
      )}
    </div>
  );
}

export function EvalReport({ report }: { report: EvalReportData }) {
  if (report.task !== "chat_sft") return null;
  const models = ranked(report.models);
  return (
    <div className="stack">
      <p className="small muted">
        {report.rows.length} câu golden. Xếp theo ROUGE-L (độ trùng từ với đáp án mẫu, 0 đến 100%): chỉ là thước đo gần đúng cho văn bản tự do, nên
        đọc vài câu trả lời thật ở dưới.
      </p>
      <Leaderboard models={models} />
      <div className="steps-title">Từng câu</div>
      <AnswerRows models={models} rows={report.rows} />
    </div>
  );
}
