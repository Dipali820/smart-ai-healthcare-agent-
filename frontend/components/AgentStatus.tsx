import type { ChatResponse, LiveStep } from "@/lib/types";

const PIPELINE = [
  { node: "intake", label: "Supervisor Agent" },
  { node: "triage", label: "Triage & Safety Agent" },
  { node: "research", label: "Medical Research Agent" },
  { node: "retrieval", label: "Knowledge Retrieval Agent" },
  { node: "analysis", label: "Medical Analysis Agent" },
  { node: "validation", label: "Response Validation Agent" },
  { node: "finalize", label: "Supervisor · finalize" },
];

type Props = { steps?: LiveStep[]; response?: ChatResponse; loading: boolean };

export default function AgentStatus({ steps, response, loading }: Props) {
  const completed = new Map<string, { status: string; ms: number; count: number }>();
  if (steps) {
    for (const s of steps) {
      const prev = completed.get(s.node);
      completed.set(s.node, { status: s.status, ms: (prev?.ms ?? 0) + s.duration_ms, count: (prev?.count ?? 0) + 1 });
    }
  }

  return (
    <div className="space-y-4">
      <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Agent pipeline</h3>
        {loading && steps ? (
          <ol className="mt-3 space-y-2">
            {PIPELINE.map((p, index) => {
              const done = completed.get(p.node);
              const nextIndex = PIPELINE.findIndex((x) => !completed.has(x.node));
              const active = !done && index === nextIndex;
              return (
                <li key={p.node} className="flex items-center gap-2 text-sm">
                  <span
                    className={`flex h-5 w-5 items-center justify-center rounded-full text-[10px] font-bold ${
                      done?.status === "failed"
                        ? "bg-red-100 text-red-700"
                        : done
                          ? "bg-brand-600 text-white"
                          : active
                            ? "animate-pulse bg-brand-100 text-brand-800"
                            : "bg-slate-100 text-slate-400"
                    }`}
                  >
                    {done ? (done.status === "failed" ? "!" : "✓") : index + 1}
                  </span>
                  <span className={done || active ? "text-slate-800" : "text-slate-400"}>{p.label}</span>
                  {done && <span className="ml-auto text-[11px] text-slate-400">{done.ms.toFixed(0)} ms</span>}
                </li>
              );
            })}
            {completed.has("emergency_response") && (
              <li className="text-sm font-medium text-red-700">Emergency rule triggered — bypassing LLM</li>
            )}
          </ol>
        ) : response ? (
          <ol className="mt-3 space-y-1.5">
            {response.agent_trace.map((s, i) => (
              <li key={i} className="flex items-center gap-2 text-sm">
                <span className={`h-2 w-2 rounded-full ${s.status === "completed" ? "bg-brand-600" : "bg-red-500"}`} />
                <span className="text-slate-700">{s.agent}</span>
                <span className="ml-auto text-[11px] text-slate-400">{s.duration_ms.toFixed(0)} ms</span>
              </li>
            ))}
          </ol>
        ) : (
          <p className="mt-2 text-sm text-slate-500">Ask a question to see the six agents work.</p>
        )}
      </section>

      {response && !loading && (
        <section className="rounded-xl border border-slate-200 bg-white p-4 text-sm shadow-sm">
          <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-500">Last response</h3>
          <dl className="mt-2 grid grid-cols-2 gap-y-1 text-xs">
            <dt className="text-slate-500">Intent</dt>
            <dd className="text-right text-slate-800">{response.intent ?? "—"}</dd>
            <dt className="text-slate-500">Safety level</dt>
            <dd className="text-right text-slate-800">{response.safety.level}</dd>
            <dt className="text-slate-500">Validation</dt>
            <dd className="text-right text-slate-800">{response.validation.status}</dd>
            <dt className="text-slate-500">Revisions</dt>
            <dd className="text-right text-slate-800">{response.validation.revisions}</dd>
            <dt className="text-slate-500">Removed claims</dt>
            <dd className="text-right text-slate-800">
              {response.validation.unsupported_claims.length + response.validation.safety_violations.length}
            </dd>
            <dt className="text-slate-500">Total time</dt>
            <dd className="text-right text-slate-800">{(response.total_ms / 1000).toFixed(2)} s</dd>
          </dl>
        </section>
      )}
    </div>
  );
}
