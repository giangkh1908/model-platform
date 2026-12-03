// Build dataset (manifest): cấu hình riêng của loại (vd. decider: system + intent + gate; chat_sft: system chung tuỳ chọn, mỗi prompt
// theo phiên bản hoặc nhãn dev / prod) + các dataset SFT (train) và Eval (val / chấm). Mỗi câu của dataset thành một dòng "như thật"
// gửi runtime. Phần riêng của loại nằm trong TaskUI (tasks.ts); file này chỉ lo phần chung.
import { useEffect, useState } from "react";
import { CopyPlus, Hammer, Play, Trash2 } from "lucide-react";
import * as ft from "../api/finetune.ts";
import { Card, Chip, Field, Segmented, Spinner } from "../components/ui.tsx";
import { LIST_POLL_MS } from "../config/app.ts";
import { formatTime, percent } from "../lib/format.ts";
import { specEntries } from "../lib/spec.ts";
import { useApp } from "../store.tsx";
import type { Build, BuildBody, BuildPreview, BuildRow, BuildSpec, BuildStats, Dataset, SpecTitle, Task } from "../types/api.ts";
import { NEW, SideList, Tile, useList, useSelected } from "./common.tsx";
import { taskUiOf, type BuildSpecState } from "./tasks.ts";

const VAL_MIN = 5;
const VAL_MAX = 30;
const VAL_DEFAULT = 10;
const SPLIT_SEED = 42;
const PREVIEW_DEBOUNCE_MS = 400;

export function buildTitle(b: Pick<Build, "name" | "version">): string {
  return `${b.name} v${b.version}`;
}

function DatasetChecks({ datasets, selected, onChange, emptyText }: { datasets: Dataset[]; selected: string[]; onChange: (ids: string[]) => void; emptyText: string }) {
  if (!datasets.length) return <span className="small muted">{emptyText}</span>;
  function toggle(id: string) {
    onChange(selected.includes(id) ? selected.filter((x) => x !== id) : [...selected, id]);
  }
  return (
    <div className="stack">
      {datasets.map((d) => (
        <label key={d.id} className="check">
          <input type="checkbox" checked={selected.includes(d.id)} onChange={() => toggle(d.id)} />
          {d.name} <span className="muted small">· {d.rows} dòng · {formatTime(d.created)}</span>
        </label>
      ))}
    </div>
  );
}

function BuildStatsView({ stats, taskId }: { stats: BuildStats; taskId: string }) {
  const ui = taskUiOf(taskId);
  const valSub = stats.val_from === "eval" ? "từ dataset Eval" : `ngẫu nhiên ${percent(stats.val_fraction_actual)}`;
  return (
    <div className="stack">
      <div className="tiles">
        <Tile label="Train" value={stats.train} sub="mẫu" />
        <Tile label="Val" value={stats.val} sub={valSub} />
        <Tile label="Mẫu trùng đã bỏ" value={stats.removed_duplicates} />
        <Tile label="Mẫu dài nhất" value={`${stats.max_chars}`} sub={`ký tự · trung bình ${stats.avg_chars}`} />
      </div>
      {stats.leaked > 0 && (
        <div className="notice warn">{stats.leaked} mẫu eval có mẫu y hệt trong phần train: điểm eval sẽ bị thổi phồng.</div>
      )}
      {ui && <ui.BuildStatsExtra stats={stats} />}
    </div>
  );
}

function ChipLine({ title, refs }: { title: string; refs: string }) {
  if (!refs) return null;
  return (
    <div className="row wrap">
      <span className="muted">{title}:</span>
      {refs.split(", ").map((t) => (
        <Chip key={t}>{t}</Chip>
      ))}
    </div>
  );
}

export function SpecView({ title }: { title: SpecTitle }) {
  return (
    <div className="stack small">
      {specEntries(title).map(([label, refs]) => (
        <ChipLine key={label} title={label} refs={refs} />
      ))}
    </div>
  );
}

const EXAMPLES_STEP = 2;

/** Mẫu sau khi build: vài dòng đầu, xem thêm nếu còn. */
function Examples({ examples, spec, taskId }: { examples: BuildRow[]; spec: BuildSpec; taskId: string }) {
  const [shown, setShown] = useState(EXAMPLES_STEP);
  const ui = taskUiOf(taskId);
  if (!ui || !examples.length) return null;
  return (
    <div className="stack">
      <div className="subhead">Mẫu sau khi build</div>
      {examples.slice(0, shown).map((e, i) => (
        <ui.ExampleRow key={i} row={e} spec={spec} />
      ))}
      {examples.length > shown && (
        <div>
          <button type="button" className="btn sm" onClick={() => setShown(shown + EXAMPLES_STEP)}>
            Xem thêm ({examples.length - shown} mẫu)
          </button>
        </div>
      )}
      {ui.examplesNote && <span className="small muted">{ui.examplesNote}</span>}
    </div>
  );
}

function usePreview(body: BuildBody, ready: boolean) {
  const [result, setResult] = useState<BuildPreview | null>(null);
  const [error, setError] = useState("");
  const key = ready ? JSON.stringify(body) : "";
  useEffect(() => {
    setResult(null);
    setError("");
    if (!key) return undefined;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      try {
        setResult(await ft.previewBuild(JSON.parse(key) as BuildBody, controller.signal));
      } catch (e) {
        if (e instanceof Error && e.name !== "AbortError") setError(e.message);
      }
    }, PREVIEW_DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [key]);
  return { result, error };
}

function versionHint(name: string, sameName: Build[], nextVersion: number): string {
  const trimmed = name.trim();
  if (!trimmed) return "Cùng tên với build cũ thì thành phiên bản tiếp theo.";
  if (!sameName.length) return `Sẽ tạo "${trimmed} v1".`;
  return `Đã có ${sameName.length} phiên bản: sẽ tạo "${trimmed} v${nextVersion}".`;
}

interface NewBuildProps {
  tasks: Task[];
  builds: Build[];
  /** Điền sẵn từ một build cũ khi bấm "Tạo phiên bản mới". */
  draft: Build | null;
  onCreated: (id: string) => void;
}

function NewBuild({ tasks, builds, draft, onCreated }: NewBuildProps) {
  const { busy, run } = useApp();
  const { items: datasets } = useList(ft.listDatasets, LIST_POLL_MS);
  const [taskId, setTaskId] = useState(draft?.task ?? tasks[0].id);
  const ui = taskUiOf(taskId);
  const refs = draft?.task === taskId ? draft.refs : undefined;
  const [name, setName] = useState(draft?.name ?? "");
  const [note, setNote] = useState("");
  const [spec, setSpec] = useState<BuildSpecState | null>(null);
  const [trainSets, setTrainSets] = useState<string[]>(refs?.datasets ?? []);
  const [evalSets, setEvalSets] = useState<string[]>(refs?.eval_datasets ?? []);
  const [dedupe, setDedupe] = useState(draft ? draft.dedupe : true);
  const [valPercent, setValPercent] = useState(draft?.val_percent ?? VAL_DEFAULT);

  const ready = Boolean(spec) && !spec?.problem && trainSets.length > 0;
  const body: BuildBody = {
    ...spec?.body,
    task: taskId,
    datasets: trainSets,
    eval_datasets: evalSets,
    dedupe,
    val_percent: valPercent,
    split_seed: SPLIT_SEED,
  };
  const { result, error } = usePreview(body, ready);
  if (!datasets || !ui) return <Card title="Đang tải…" />;

  function selectTask(id: string) {
    setTaskId(id);
    setSpec(null);
    setTrainSets([]);
    setEvalSets([]);
  }

  const ofTask = datasets.filter((d) => d.task === taskId);
  const sameName = builds.filter((b) => b.task === taskId && b.name.toLowerCase() === name.trim().toLowerCase());
  const nextVersion = Math.max(0, ...sameName.map((b) => b.version)) + 1;

  let problem = "";
  if (!name.trim()) problem = "Đặt tên cho build.";
  else if (!spec) problem = "Đang tải…";
  else if (spec.problem) problem = spec.problem;
  else if (!trainSets.length) problem = "Chọn ít nhất một dataset SFT.";
  else if (error) problem = error;
  else if (!result) problem = "Đang ghép thử…";

  async function submit() {
    const created = await run(() => ft.createBuild({ ...body, name, note }));
    if (created) onCreated(created.id);
  }

  return (
    <Card
      title={draft ? `Phiên bản mới của "${draft.name}"` : "Build mới"}
      actions={
        tasks.length > 1 &&
        !draft && <Segmented value={taskId} onChange={selectTask} options={tasks.map((t) => ({ id: t.id, label: t.name }))} />
      }
    >
      <p className="small muted">{ui.buildIntro}</p>
      <div className="form-grid">
        <Field label="Tên build" hint={versionHint(name, sameName, nextVersion)}>
          <input value={name} maxLength={60} placeholder="vd. cskh" onChange={(e) => setName(e.target.value)} />
        </Field>
        <Field label="Ghi chú" hint="Phiên bản này thay đổi gì (không bắt buộc).">
          <input value={note} maxLength={300} onChange={(e) => setNote(e.target.value)} />
        </Field>
      </div>

      <ui.BuildSpecForm key={taskId} initial={refs} onChange={setSpec} />

      <div className="subhead">Dataset SFT (train)</div>
      <DatasetChecks datasets={ofTask.filter((d) => d.source === "sft")} selected={trainSets} onChange={setTrainSets} emptyText="Chưa có dataset SFT." />
      <label className="check">
        <input type="checkbox" checked={dedupe} onChange={(e) => setDedupe(e.target.checked)} />
        Bỏ mẫu trùng y hệt (giữ một bản)
      </label>

      <div className="subhead">Dataset Eval (không bắt buộc)</div>
      <p className="small muted">Có dataset Eval thì nó làm val khi train và tự được chấm sau khi train. Không có thì chia val ngẫu nhiên từ phần train.</p>
      <DatasetChecks
        datasets={ofTask.filter((d) => d.source === "eval")}
        selected={evalSets}
        onChange={setEvalSets}
        emptyText="Chưa có dataset Eval: val chia ngẫu nhiên."
      />
      {evalSets.length === 0 && (
        <div className="split-slider">
          <span className="field-label">Tỉ lệ val</span>
          <input type="range" min={VAL_MIN} max={VAL_MAX} value={valPercent} onChange={(e) => setValPercent(Number(e.target.value))} />
          <b className="num">{valPercent}%</b>
          <span className="small muted">train {100 - valPercent}%</span>
        </div>
      )}

      {ready && !result && !error && (
        <span className="small muted">
          <Spinner /> Đang ghép thử…
        </span>
      )}
      {error && <div className="notice bad">{error}</div>}
      {result && <SpecView title={result.spec_title} />}
      {result && <BuildStatsView stats={result} taskId={taskId} />}
      {result && <Examples examples={result.examples} spec={result.spec} taskId={taskId} />}

      <div className="row wrap submit-row">
        <button type="button" className="btn primary" disabled={busy || Boolean(problem)} onClick={submit}>
          <Hammer size={14} /> Build
        </button>
        {problem && <span className="small muted">{problem}</span>}
      </div>
    </Card>
  );
}

function DatasetList({ title, list }: { title: string; list: { id: string; name: string; rows: number }[] }) {
  if (!list.length) return null;
  return (
    <div className="row wrap small">
      <span className="muted">{title}:</span>
      {list.map((d) => (
        <Chip key={d.id}>
          {d.name} · {d.rows}
        </Chip>
      ))}
    </div>
  );
}

interface DetailProps {
  id: string;
  onDeleted: () => void;
  onTrain: (buildId: string) => void;
  onNewVersion: (build: Build) => void;
}

function BuildDetail({ id, onDeleted, onTrain, onNewVersion }: DetailProps) {
  const { busy, run, confirm } = useApp();
  const [data, setData] = useState<{ build: Build; examples: BuildRow[] } | null>(null);
  useEffect(() => {
    setData(null);
    ft.getBuild(id)
      .then(setData)
      .catch(() => {});
  }, [id]);
  if (!data) return <Card title="Đang tải…" />;
  const b = data.build;

  async function remove() {
    const ok = await confirm({
      title: `Xoá build "${buildTitle(b)}"?`,
      message: "Các job đã train từ build này vẫn giữ nguyên dữ liệu của chúng.",
      confirmLabel: "Xoá",
      danger: true,
    });
    if (ok && (await run(() => ft.deleteBuild(id)))) onDeleted();
  }

  return (
    <Card>
      <div className="row between wrap">
        <div className="job-title">{buildTitle(b)}</div>
        <div className="row wrap">
          <button type="button" className="btn sm" onClick={() => onNewVersion(b)} title="Điền sẵn lựa chọn của build này">
            <CopyPlus size={14} /> Tạo phiên bản mới
          </button>
          <button type="button" className="btn sm primary" onClick={() => onTrain(b.id)}>
            <Play size={14} /> Train từ build này
          </button>
          <button type="button" className="btn sm danger" disabled={busy} onClick={remove}>
            <Trash2 size={14} /> Xoá
          </button>
        </div>
      </div>
      <div className="row wrap small muted">
        <span>tạo lúc {formatTime(b.created)}</span>
        <span>· {b.dedupe ? "đã bỏ câu trùng" : "giữ câu trùng"}</span>
        {b.has_eval && <Chip kind="ok">có phần eval: tự eval sau khi train</Chip>}
      </div>
      {b.note && <div className="notice">{b.note}</div>}
      <SpecView title={b.manifest.spec_title} />
      <DatasetList title="Train" list={b.manifest.datasets} />
      <DatasetList title="Eval" list={b.manifest.eval_datasets} />
      <BuildStatsView stats={b.stats} taskId={b.task} />
      <Examples examples={data.examples} spec={b.task_config} taskId={b.task} />
    </Card>
  );
}

export default function Builds({ tasks, onTrain }: { tasks: Task[]; onTrain: (buildId: string) => void }) {
  const { items, reload } = useList(ft.listBuilds, LIST_POLL_MS);
  const [selected, select] = useSelected("finetune.build");
  const [draft, setDraft] = useState<Build | null>(null);
  if (!items) return <Card title="Đang tải…" />;
  const view = items.some((b) => b.id === selected) ? selected : NEW;

  return (
    <div className="ft-layout">
      <SideList
        title="Build"
        newLabel="Build mới"
        items={items}
        view={view}
        onSelect={(id) => {
          setDraft(null);
          select(id);
        }}
        empty="Chưa có build nào."
        renderRow={(b) => (
          <>
            <span className="ft-job-name">{buildTitle(b)}</span>
            <span className="small muted">
              {b.stats.train} train · {b.stats.val} val{b.has_eval ? " (eval)" : ""} · {formatTime(b.created)}
            </span>
          </>
        )}
      />
      <div className="stack">
        {view === NEW ? (
          <NewBuild
            key={draft?.id ?? "blank"}
            tasks={tasks}
            builds={items}
            draft={draft}
            onCreated={(id) => {
              setDraft(null);
              select(id);
              reload();
            }}
          />
        ) : (
          <BuildDetail
            id={view}
            onTrain={onTrain}
            onNewVersion={(b) => {
              setDraft(b);
              select(NEW);
            }}
            onDeleted={() => {
              select(NEW);
              reload();
            }}
          />
        )}
      </div>
    </div>
  );
}
