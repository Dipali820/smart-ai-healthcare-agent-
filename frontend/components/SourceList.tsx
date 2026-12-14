import type { SourceReference } from "@/lib/types";

export default function SourceList({ sources, idPrefix }: { sources: SourceReference[]; idPrefix: string }) {
  return (
    <details className="mt-2 rounded-xl border border-slate-200 bg-white/70 text-sm" open>
      <summary className="cursor-pointer select-none px-4 py-2 text-xs font-semibold uppercase tracking-wide text-slate-500">
        Sources ({sources.length})
      </summary>
      <ol className="space-y-2 px-4 pb-3">
        {sources.map((s) => (
          <li key={s.chunk_id} id={`${idPrefix}-src-${s.id}`} className="rounded-lg bg-slate-50 p-3 target:ring-2 target:ring-brand-600">
            <div className="flex items-start justify-between gap-2">
              <p className="font-medium text-slate-800">
                <span className="mr-1.5 text-brand-700">[{s.id}]</span>
                {s.url ? (
                  <a href={s.url} target="_blank" rel="noopener noreferrer" className="hover:underline">
                    {s.title}
                  </a>
                ) : (
                  s.title
                )}
              </p>
              <span className="shrink-0 text-[11px] text-slate-500" title="Cosine similarity to your question">
                {(s.score * 100).toFixed(0)}% match
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              {[s.publisher, s.page ? `page ${s.page}` : null].filter(Boolean).join(" · ")}
            </p>
            <p className="mt-1.5 text-xs leading-relaxed text-slate-600">“{s.excerpt}”</p>
          </li>
        ))}
      </ol>
    </details>
  );
}
