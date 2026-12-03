// Tách văn bản theo các khoảng ký tự để tô màu (vd. phần model học trong hội thoại đã qua chat template).

export interface TextSegment {
  text: string;
  marked: boolean;
}

/** Cắt text theo các khoảng [bắt đầu, kết thúc); khoảng chồng nhau hoặc ngoài text được xử lý an toàn. */
export function splitByRanges(text: string, ranges: [number, number][]): TextSegment[] {
  const sorted = [...ranges].sort((a, b) => a[0] - b[0]);
  const segments: TextSegment[] = [];
  let pos = 0;
  for (const [rawStart, rawEnd] of sorted) {
    const start = Math.max(pos, Math.min(rawStart, text.length));
    const end = Math.min(text.length, rawEnd);
    if (end <= start) continue;
    if (start > pos) segments.push({ text: text.slice(pos, start), marked: false });
    segments.push({ text: text.slice(start, end), marked: true });
    pos = end;
  }
  if (pos < text.length) segments.push({ text: text.slice(pos), marked: false });
  return segments;
}
