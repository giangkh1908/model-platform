import { useState, type ComponentType } from "react";
import { FlaskConical, Loader } from "lucide-react";
import { Card, Chip, Empty } from "../components/ui.tsx";
import { STORAGE_KEYS } from "../config/app.ts";
import { modeName, modeOf, runtimeName } from "../config/runtime.ts";
import { loadLocal, saveLocal } from "../lib/browser.ts";
import { useModelActions } from "../modelActions.ts";
import Chat from "../playground/Chat.tsx";
import Decide from "../playground/Decide.tsx";
import Embed from "../playground/Embed.tsx";
import ImageGen from "../playground/ImageGen.tsx";
import Rerank from "../playground/Rerank.tsx";
import Speak from "../playground/Speak.tsx";
import { useApp } from "../store.tsx";
import type { Status } from "../types/api.ts";

/** Props chung của mọi khung thử model. */
export interface PanelProps {
  modelId: string;
}

/** Mỗi chế độ chạy model một khung thử. Thêm chế độ mới: thêm một mục ở đây. */
const PANELS: Record<string, ComponentType<PanelProps>> = { chat: Chat, decide: Decide, embed: Embed, rerank: Rerank, image: ImageGen, tts: Speak };

function NotRunning({ status }: { status: Status }) {
  const { busy } = useApp();
  const { start } = useModelActions();
  const ready = status.models.filter((m) => m.status === "ready");
  const starting = status.instances.filter((i) => i.state === "starting");

  if (starting.length > 0) {
    return (
      <Card>
        <Empty icon={Loader} title={`Đang khởi động ${starting.map((i) => i.id).join(", ")}…`}>
          Đợi model nạp xong vào GPU. Tiến trình hiện ở trang Log.
        </Empty>
      </Card>
    );
  }
  return (
    <Card>
      <Empty icon={FlaskConical} title="Chưa có model nào chạy">
        Bật một model để thử:
      </Empty>
      <div className="row wrap center">
        {ready.map((m) => (
          <button key={m.id} type="button" className="btn" disabled={busy} onClick={() => start(m)}>
            {m.id} <span className="muted small">· {modeName(modeOf(m))}</span>
          </button>
        ))}
      </div>
    </Card>
  );
}

export default function Playground() {
  const { status } = useApp();
  const [chosen, setChosen] = useState(() => loadLocal<string>(STORAGE_KEYS.playgroundModel, ""));
  if (!status) return <div className="muted">Đang tải…</div>;

  const running = status.instances.filter((i) => i.state === "running");
  if (running.length === 0) return <NotRunning status={status} />;

  const instance = running.find((i) => i.id === chosen) ?? running[0];
  const Panel = PANELS[instance.mode ?? "chat"] ?? Chat;

  function choose(id: string) {
    setChosen(id);
    saveLocal(STORAGE_KEYS.playgroundModel, id);
  }

  return (
    <Card
      title={instance.id}
      actions={
        <div className="row">
          {running.length > 1 && (
            <select value={instance.id} onChange={(e) => choose(e.target.value)} aria-label="Model đích">
              {running.map((i) => (
                <option key={i.id} value={i.id}>
                  {i.id}
                </option>
              ))}
            </select>
          )}
          <Chip>{instance.runtime ? runtimeName(instance.runtime) : "?"}</Chip>
          <Chip>{instance.mode ? modeName(instance.mode) : "?"}</Chip>
        </div>
      }
    >
      <Panel key={instance.id} modelId={instance.id} />
    </Card>
  );
}
