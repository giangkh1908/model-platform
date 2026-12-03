// Chọn prompt (theo phiên bản hoặc nhãn dev / prod) cho form build của các loại fine-tune.
import { Plus, X } from "lucide-react";
import { PROMPT_LABELS } from "../config/app.ts";
import type { PromptRef, PromptSummary } from "../types/api.ts";

/** Giá trị của ô phiên bản: "" = mới nhất, "label:prod" = theo nhãn, "3" = v3. */
function refValue(ref: PromptRef | null): string {
  if (ref?.label) return `label:${ref.label}`;
  if (ref?.version) return String(ref.version);
  return "";
}

function refFromValue(id: string, value: string): PromptRef {
  if (value.startsWith("label:")) return { id, label: value.slice(6) as PromptRef["label"] };
  if (value) return { id, version: Number(value) };
  return { id };
}

export interface PickerProps {
  items: PromptSummary[];
  value: PromptRef | null;
  onChange: (ref: PromptRef | null) => void;
  placeholder: string;
  exclude?: string[];
}

/** Chọn một prompt và phiên bản (mới nhất / theo nhãn dev, prod / số cụ thể). */
export function PromptPicker({ items, value, onChange, placeholder, exclude = [] }: PickerProps) {
  const item = items.find((p) => p.id === value?.id);
  return (
    <div className="input-row">
      <select value={value?.id ?? ""} onChange={(e) => onChange(e.target.value ? { id: e.target.value } : null)}>
        <option value="">{placeholder}</option>
        {items
          .filter((p) => p.id === value?.id || !exclude.includes(p.id))
          .map((p) => (
            <option key={p.id} value={p.id}>
              {p.name}
            </option>
          ))}
      </select>
      <select className="auto" value={refValue(value)} disabled={!item} onChange={(e) => item && onChange(refFromValue(item.id, e.target.value))}>
        <option value="">{item ? `mới nhất (v${item.latest})` : "phiên bản"}</option>
        {item &&
          [...PROMPT_LABELS]
            .reverse()
            .filter((label) => item.labels[label])
            .map((label) => (
              <option key={label} value={`label:${label}`}>
                nhãn {label} (v{item.labels[label]})
              </option>
            ))}
        {(item?.versions ?? []).map((v) => (
          <option key={v.version} value={v.version}>
            v{v.version}
          </option>
        ))}
      </select>
    </div>
  );
}

interface PromptListProps {
  items: PromptSummary[];
  refs: (PromptRef | null)[];
  onChange: (refs: (PromptRef | null)[]) => void;
  addLabel: string;
  emptyText: string;
}

/** Danh sách prompt (intent hoặc gate) đã chọn, thêm / bỏ từng cái. */
export function PromptList({ items, refs, onChange, addLabel, emptyText }: PromptListProps) {
  const chosen = refs.flatMap((r) => (r ? [r.id] : []));
  function set(i: number, ref: PromptRef | null) {
    onChange(refs.map((r, j) => (j === i ? ref : r)));
  }
  function chooseAll() {
    const rest = items.filter((p) => !chosen.includes(p.id)).map((p): PromptRef => ({ id: p.id }));
    onChange([...refs.filter((r): r is PromptRef => r !== null), ...rest]);
  }
  return (
    <div className="stack">
      {refs.length === 0 && <span className="small muted">{emptyText}</span>}
      {refs.map((r, i) => (
        <div key={i} className="row">
          <PromptPicker items={items} value={r} placeholder="-- chọn --" exclude={chosen} onChange={(ref) => set(i, ref)} />
          <button type="button" className="icon-btn" title="Bỏ" onClick={() => onChange(refs.filter((_, j) => j !== i))}>
            <X size={14} />
          </button>
        </div>
      ))}
      <div className="row wrap">
        <button type="button" className="btn sm" onClick={() => onChange([...refs, null])}>
          <Plus size={14} /> {addLabel}
        </button>
        {items.length > chosen.length && (
          <button type="button" className="btn sm ghost" onClick={chooseAll}>
            Chọn tất cả
          </button>
        )}
      </div>
    </div>
  );
}
