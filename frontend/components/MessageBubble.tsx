import { Fragment, type ReactNode } from "react";
import type { ChatMessage } from "@/lib/types";
import SourceList from "./SourceList";

/** Render [n] citations as small superscript links to the matching source. */
function withCitations(text: string, key: string): ReactNode[] {
  return text.split(/(\[\d+\])/g).map((part, i) => {
    const match = part.match(/^\[(\d+)\]$/);
    if (!match) return <Fragment key={`${key}-${i}`}>{part}</Fragment>;
    return (
      <a
        key={`${key}-${i}`}
        href={`#${key}-src-${match[1]}`}
        className="mx-0.5 inline-flex h-4 min-w-4 items-center justify-center rounded bg-brand-100 px-1 align-super text-[10px] font-semibold text-brand-800 no-underline hover:bg-brand-600 hover:text-white"
      >
        {match[1]}
      </a>
    );
  });
}

/** Minimal, safe text renderer: paragraphs and bullet lists (no HTML injection). */
function FormattedText({ text, id }: { text: string; id: string }) {
  const blocks: ReactNode[] = [];
  let bullets: string[] = [];
  const flush = () => {
    if (bullets.length) {
      blocks.push(
        <ul key={`ul-${blocks.length}`} className="my-2 list-disc space-y-1 pl-5">
          {bullets.map((b, i) => (
            <li key={i}>{withCitations(b, id)}</li>
          ))}
        </ul>,
      );
      bullets = [];
    }
  };
  text.split("\n").forEach((line) => {
    const bullet = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) {
      bullets.push(bullet[1]);
      return;
    }
    flush();
    if (line.trim()) blocks.push(<p key={`p-${blocks.length}`} className="my-1.5">{withCitations(line, id)}</p>);
  });
  flush();
  return <>{blocks}</>;
}

const LABELS: Record<string, { text: string; className: string }> = {
  refusal: { text: "Safety policy", className: "bg-amber-50 text-amber-800" },
  no_information: { text: "Not in knowledge base", className: "bg-slate-100 text-slate-700" },
  out_of_scope: { text: "Out of scope", className: "bg-slate-100 text-slate-700" },
  error: { text: "Error", className: "bg-red-50 text-red-700" },
};

export default function MessageBubble({ message }: { message: ChatMessage }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-brand-700 px-4 py-2.5 text-sm text-white shadow-sm">
          {message.content}
        </div>
      </div>
    );
  }

  const r = message.response;
  if (r?.response_type === "emergency") {
    return (
      <div role="alert" className="max-w-[92%] rounded-2xl rounded-tl-sm border-2 border-red-300 bg-red-50 px-4 py-3 text-sm text-red-900 shadow-sm">
        <FormattedText text={message.content} id={message.id} />
        <a
          href="tel:112"
          className="mt-3 inline-flex items-center rounded-lg bg-red-600 px-4 py-2 text-sm font-semibold text-white hover:bg-red-700"
        >
          Call 112 now
        </a>
      </div>
    );
  }

  const label = message.error ? LABELS.error : r ? LABELS[r.response_type] : undefined;
  const lowGrounding = r?.validation.grounding_score != null && r.validation.grounding_score < 0.6;

  return (
    <div className="max-w-[92%]">
      <div
        className={`rounded-2xl rounded-tl-sm border px-4 py-3 text-sm leading-relaxed shadow-sm ${
          message.error ? "border-red-200 bg-red-50 text-red-800" : "border-slate-200 bg-white text-slate-800"
        }`}
      >
        {label && (
          <span className={`mb-2 inline-block rounded-full px-2 py-0.5 text-[11px] font-medium ${label.className}`}>{label.text}</span>
        )}
        <FormattedText text={message.content} id={message.id} />
        {r && r.response_type === "answer" && (
          <div className="mt-2 flex flex-wrap gap-2 text-[11px] text-slate-500">
            <span className="rounded bg-slate-100 px-1.5 py-0.5">Validation: {r.validation.status}</span>
            {r.validation.grounding_score != null && (
              <span className={`rounded px-1.5 py-0.5 ${lowGrounding ? "bg-amber-50 text-amber-800" : "bg-slate-100"}`}>
                Grounding {(r.validation.grounding_score * 100).toFixed(0)}%
              </span>
            )}
            <span className="rounded bg-slate-100 px-1.5 py-0.5">{(r.total_ms / 1000).toFixed(1)}s</span>
          </div>
        )}
      </div>
      {r && r.sources.length > 0 && <SourceList sources={r.sources} idPrefix={message.id} />}
    </div>
  );
}
