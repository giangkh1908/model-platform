import { Boxes, Download, FlaskConical, Play, Power, Square } from "lucide-react";
import { Bar, Card, Chip, CopyButton, Empty, Meter, Sparkline, StatusDot } from "../components/ui.tsx";
import { logLevel, useGpuHistory, useLogs } from "../hooks.ts";
import { endpointOf, modeName, modeOf, runtimeName } from "../config/runtime.ts";
import { duration, gb, percent, speed } from "../lib/format.ts";
import { instanceOf, useModelActions } from "../modelActions.ts";
import { go, useApp } from "../store.tsx";
import type { GpuInfo, GpuSample, ModelInstance, Status } from "../types/api.ts";

function instanceDescription(instance: ModelInstance): string {
  if (instance.state === "starting") {
    const elapsed = instance.uptime ? ` (${duration(instance.uptime)})` : "";
    return `Đang nạp model vào GPU${elapsed}. Xem tiến trình ở trang Log.`;
  }
  const parts = [instance.runtime ? runtimeName(instance.runtime) : "", instance.mode ? modeName(instance.mode) : ""];
  parts.push(`cổng ${instance.port}`);
  if (instance.uptime) parts.push(`đã chạy ${duration(instance.uptime)}`);
  if (instance.load_seconds) parts.push(`nạp mất ${duration(instance.load_seconds)}`);
  if (!instance.managed) parts.push("bật từ ngoài nền tảng");
  return parts.filter(Boolean).join(" · ");
}

function InstanceRow({ instance }: { instance: ModelInstance }) {
  const { busy } = useApp();
  const { stop } = useModelActions();
  const endpoint = instance.state === "running" ? instance.url + endpointOf(instance.runtime, instance.mode) : null;

  return (
    <div className="list-row">
      <StatusDot state={instance.state} />
      <div className="grow">
        <div className="strong">{instance.id}</div>
        <div className="muted small">{instanceDescription(instance)}</div>
        {endpoint && (
          <div className="endpoint">
            <code>POST {endpoint}</code>
            <CopyButton text={endpoint} />
          </div>
        )}
      </div>
      <button type="button" className="btn sm" onClick={() => stop(instance.id)} disabled={busy}>
        <Square size={14} /> Tắt
      </button>
    </div>
  );
}

function RunningCard({ status }: { status: Status }) {
  const { busy } = useApp();
  const { stopAll, shutdownWsl } = useModelActions();
  const running = status.instances.some((i) => i.state === "running");

  return (
    <Card title="Model đang chạy" className="hero">
      {status.instances.length === 0 && (
        <div className="hero-state">
          <StatusDot state="stopped" />
          <div>
            <div className="hero-title">Không có model nào chạy</div>
            <div className="muted">GPU rảnh, không tốn VRAM.</div>
          </div>
        </div>
      )}
      <div className="list">
        {status.instances.map((i) => (
          <InstanceRow key={i.id} instance={i} />
        ))}
      </div>
      <div className="row wrap">
        {running && (
          <button type="button" className="btn primary" onClick={() => go("playground")}>
            <FlaskConical size={16} /> Thử model
          </button>
        )}
        <button type="button" className="btn" onClick={stopAll} disabled={busy || status.instances.length === 0}>
          <Square size={16} /> Tắt tất cả
        </button>
        <button type="button" className="btn danger" onClick={shutdownWsl} disabled={busy || !status.wsl}>
          <Power size={16} /> Tắt hẳn WSL
        </button>
        <span className="muted small">{status.wsl ? "WSL đang bật" : "WSL đang tắt"}</span>
      </div>
    </Card>
  );
}

interface GpuChart {
  label: string;
  value: string;
  fraction: number;
  values: number[];
  max: number;
  hot?: number;
}

/** Mẫu lịch sử của một chỉ số (bỏ mẫu không đọc được). */
function seriesOf(history: GpuSample[], key: "util" | "mem" | "power" | "temp"): number[] {
  return history.flatMap((s) => (s[key] == null ? [] : [s[key] as number]));
}

function gpuCharts(gpu: GpuInfo, history: GpuSample[]): GpuChart[] {
  const util = gpu.util ?? 0;
  const memUsed = gpu.mem_used ?? 0;
  const memTotal = gpu.mem_total || 1;
  const power = gpu.power ?? 0;
  const powerLimit = gpu.power_limit || 1;
  const temp = gpu.temp ?? 0;
  return [
    { label: "Tải GPU", value: `${util}%`, fraction: util / 100, values: seriesOf(history, "util"), max: 100 },
    {
      label: "VRAM",
      value: `${(memUsed / 1024).toFixed(1)} / ${(memTotal / 1024).toFixed(0)} GB`,
      fraction: memUsed / memTotal,
      values: seriesOf(history, "mem"),
      max: memTotal,
      hot: 0.92,
    },
    { label: "Điện năng", value: `${power.toFixed(0)} / ${powerLimit.toFixed(0)} W`, fraction: power / powerLimit, values: seriesOf(history, "power"), max: powerLimit },
    { label: "Nhiệt độ", value: `${temp}°C`, fraction: temp / 90, values: seriesOf(history, "temp"), max: 90, hot: 0.83 },
  ];
}

function GpuCard({ status }: { status: Status }) {
  const history = useGpuHistory();
  const gpu = status.gpu;
  if (!gpu) {
    return (
      <Card title="GPU">
        <Empty title="Không đọc được GPU">nvidia-smi không trả về dữ liệu.</Empty>
      </Card>
    );
  }
  const charts = gpuCharts(gpu, history);
  return (
    <Card title="GPU" actions={<span className="muted small">{gpu.name}</span>}>
      <div className="gpu-grid">
        {charts.map((c) => (
          <div key={c.label} className="gpu-cell">
            <Meter label={c.label} value={c.value} fraction={c.fraction} hot={c.hot} />
            <Sparkline values={c.values} max={c.max} />
          </div>
        ))}
      </div>
      <div className="muted small">Biểu đồ: 10 phút gần nhất</div>
    </Card>
  );
}

function QuickLaunch({ status }: { status: Status }) {
  const { busy } = useApp();
  const { start } = useModelActions();
  const ready = status.models.filter((m) => m.status === "ready");
  return (
    <Card
      title="Bật nhanh"
      className="span2"
      actions={
        <button type="button" className="btn ghost sm" onClick={() => go("models")}>
          Quản lý model
        </button>
      }
    >
      {ready.length === 0 && (
        <Empty icon={Boxes} title="Chưa có model sẵn sàng">
          Thêm model ở trang Model.
        </Empty>
      )}
      <div className="list">
        {ready.map((m) => {
          const instance = instanceOf(status, m);
          const active = instance !== undefined;
          return (
            <div key={m.id} className={`list-row ${active ? "active" : ""}`}>
              <div className="grow">
                <div className="strong">{m.id}</div>
                <div className="muted small">
                  {runtimeName(m.runtime)} · {modeName(modeOf(m))} · {gb(m.size)}
                </div>
              </div>
              {active ? (
                <Chip kind="ok">{instance.state === "running" ? "Đang chạy" : "Đang khởi động"}</Chip>
              ) : (
                <button type="button" className="btn sm primary" disabled={busy} onClick={() => start(m)}>
                  <Play size={14} /> Bật
                </button>
              )}
            </div>
          );
        })}
      </div>
    </Card>
  );
}

function Downloads({ status }: { status: Status }) {
  const downloading = status.models.filter((m) => m.status === "downloading");
  if (!downloading.length) return null;
  return (
    <Card title="Đang tải" className="span2">
      <div className="list">
        {downloading.map((m) => (
          <div key={m.id} className="list-row column">
            <div className="row between">
              <span className="strong">
                <Download size={14} /> {m.id}
              </span>
              <span className="muted small num">
                {percent(m.progress ?? 0, 0)}
                {m.speed ? ` · ${speed(m.speed)}` : ""}
              </span>
            </div>
            <Bar fraction={m.progress} />
          </div>
        ))}
      </div>
    </Card>
  );
}

function RecentLogs() {
  const { lines } = useLogs();
  const recent = lines.slice(-14);
  return (
    <Card
      title="Log gần đây"
      className="span2"
      actions={
        <button type="button" className="btn ghost sm" onClick={() => go("logs")}>
          Xem tất cả
        </button>
      }
    >
      <pre className="logs short">
        {recent.length === 0 && <span className="muted">Chưa có log.</span>}
        {recent.map((l) => (
          <div key={l.seq} className={`log-line ${logLevel(l.text)}`}>
            <span className="log-src">[{l.source}]</span> {l.text}
          </div>
        ))}
      </pre>
    </Card>
  );
}

export default function Dashboard() {
  const { status } = useApp();
  if (!status) return <div className="muted">Đang tải…</div>;
  return (
    <div className="grid">
      <RunningCard status={status} />
      <GpuCard status={status} />
      <Downloads status={status} />
      <QuickLaunch status={status} />
      <RecentLogs />
    </div>
  );
}
