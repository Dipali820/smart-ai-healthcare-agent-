import type { ReactNode } from "react";
import type { AssistantResponse, ConversationMessage, DoctorContact, MedicineCard } from "@/lib/assistant";
import { MicIcon, MiraAvatar, PillIcon, StethoscopeIcon } from "./icons";

function FormattedText({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  let bullets: string[] = [];
  const flush = () => {
    if (bullets.length) {
      blocks.push(
        <ul key={`ul-${blocks.length}`} className="my-2 list-disc space-y-1 pl-5">
          {bullets.map((b, i) => (
            <li key={i}>{b}</li>
          ))}
        </ul>,
      );
      bullets = [];
    }
  };
  text.split("\n").forEach((line) => {
    const bullet = line.match(/^\s*(?:[-*•]|\d+[.)])\s+(.*)$/);
    if (bullet) return void bullets.push(bullet[1].replace(/\*\*/g, ""));
    flush();
    if (line.trim()) blocks.push(<p key={`p-${blocks.length}`} className="my-1.5">{line.replace(/\*\*/g, "")}</p>);
  });
  flush();
  return <>{blocks}</>;
}

const URGENCY: Record<string, { text: string; className: string }> = {
  self_care: { text: "Self-care at home", className: "bg-emerald-50 text-emerald-800 border-emerald-200" },
  see_doctor_soon: { text: "See a doctor in 1–3 days if not better", className: "bg-amber-50 text-amber-800 border-amber-200" },
  see_doctor_today: { text: "See a doctor today", className: "bg-orange-50 text-orange-800 border-orange-200" },
  emergency: { text: "Emergency – get help now", className: "bg-red-50 text-red-800 border-red-200" },
};

function MedicineInfoCard({ med }: { med: MedicineCard }) {
  return (
    <div className="rounded-2xl bg-white p-3.5 text-xs shadow-sm ring-1 ring-slate-200/70">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
            <span className="flex h-6 w-6 items-center justify-center rounded-lg bg-teal-50 text-teal-700">
              <PillIcon className="h-3.5 w-3.5" />
            </span>
            <span className="first-letter:uppercase">{med.name}</span>
          </p>
          {med.common_brands && <p className="text-slate-500">Brands: {med.common_brands}</p>}
        </div>
        <span
          className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-medium ${
            med.otc ? "bg-emerald-50 text-emerald-700" : "bg-amber-50 text-amber-800"
          }`}
        >
          {med.otc ? "Over the counter" : "Prescription only"}
        </span>
      </div>
      <dl className="mt-2 space-y-1 text-slate-700">
        {med.purpose && (
          <div>
            <dt className="inline font-medium">Used for: </dt>
            <dd className="inline">{med.purpose}</dd>
          </div>
        )}
        {med.how_to_take && (
          <div>
            <dt className="inline font-medium">How to take: </dt>
            <dd className="inline">{med.how_to_take}</dd>
          </div>
        )}
        {med.cautions && (
          <div>
            <dt className="inline font-medium">Cautions: </dt>
            <dd className="inline">{med.cautions}</dd>
          </div>
        )}
      </dl>
      {med.label && (
        <details className="mt-2 rounded-lg bg-slate-50 p-2">
          <summary className="cursor-pointer font-medium text-slate-600">Official drug label (US FDA)</summary>
          <div className="mt-1 space-y-1 text-slate-600">
            {med.label.purpose && <p><b>Purpose:</b> {med.label.purpose}</p>}
            {med.label.uses && <p><b>Uses:</b> {med.label.uses}</p>}
            {med.label.do_not_use && <p><b>Do not use:</b> {med.label.do_not_use}</p>}
            {med.label.warnings && <p><b>Warnings:</b> {med.label.warnings}</p>}
            {med.label.source_url && (
              <a href={med.label.source_url} target="_blank" rel="noreferrer" className="text-teal-700 underline">
                Full label on DailyMed
              </a>
            )}
          </div>
        </details>
      )}
    </div>
  );
}

export function DoctorConnect({ doctor, urgent }: { doctor: DoctorContact; urgent?: boolean }) {
  return (
    <div
      className={`rounded-2xl p-3.5 text-sm ring-1 ${
        urgent ? "bg-rose-50 ring-rose-200" : "bg-gradient-to-r from-teal-50 to-indigo-50 ring-teal-100"
      }`}
    >
      <p className="flex items-center gap-2 font-semibold text-slate-900">
        <StethoscopeIcon className="h-4 w-4 text-teal-700" /> Connect with a doctor
      </p>
      <div className="mt-2 flex flex-wrap gap-2">
        {doctor.phone && (
          <a href={`tel:${doctor.phone}`} className="rounded-full bg-gradient-to-r from-teal-500 to-indigo-500 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm hover:brightness-110">
            Call doctor ({doctor.phone})
          </a>
        )}
        {doctor.booking_url && (
          <a
            href={doctor.booking_url}
            target="_blank"
            rel="noreferrer"
            className="rounded-full bg-white px-3.5 py-1.5 text-xs font-semibold text-teal-800 shadow-sm ring-1 ring-teal-200 hover:bg-teal-50"
          >
            {doctor.label || "Book a consultation"}
          </a>
        )}
        <a
          href={`tel:${doctor.emergency_number}`}
          className="rounded-full bg-rose-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm hover:bg-rose-500"
        >
          Emergency {doctor.emergency_number}
        </a>
      </div>
    </div>
  );
}

function Extras({ r }: { r: AssistantResponse }) {
  const urgency = URGENCY[r.urgency];
  const showUrgency = r.stage === "assessment" || r.urgency !== "self_care";
  return (
    <div className="mt-2 space-y-2">
      {showUrgency && urgency && (
        <span className={`inline-block rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${urgency.className}`}>{urgency.text}</span>
      )}
      {r.possible_conditions.length > 0 && (
        <p className="text-xs text-slate-600">
          <span className="font-medium">Possible causes:</span> {r.possible_conditions.join(" · ")}
        </p>
      )}
      {r.medicines.length > 0 && (
        <div className="grid gap-2 sm:grid-cols-2">
          {r.medicines.map((m) => (
            <MedicineInfoCard key={m.name} med={m} />
          ))}
        </div>
      )}
      {r.recommend_doctor && r.stage !== "gathering" && <DoctorConnect doctor={r.doctor} urgent={r.urgency === "emergency"} />}
    </div>
  );
}

export default function AssistantMessage({ message }: { message: ConversationMessage }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[85%] rounded-3xl rounded-tr-md bg-gradient-to-br from-teal-500 to-indigo-500 px-4 py-2.5 text-sm text-white shadow-md shadow-teal-500/15">
          {message.viaVoice && <MicIcon className="mr-1.5 inline h-3.5 w-3.5 opacity-75" aria-label="spoken" />}
          {message.content}
        </div>
      </div>
    );
  }
  const r = message.response;
  const emergency = r?.stage === "emergency";
  return (
    <div className="flex max-w-[92%] items-start gap-2.5">
      <div className="mt-0.5">
        <MiraAvatar size={30} />
      </div>
      <div className="min-w-0 flex-1">
        <div
          role={emergency ? "alert" : undefined}
          className={`rounded-3xl rounded-tl-md px-4 py-3 text-sm leading-relaxed shadow-sm ring-1 ${
            message.error
              ? "bg-rose-50 text-rose-800 ring-rose-200"
              : emergency
                ? "bg-rose-50 text-rose-900 ring-2 ring-rose-300"
                : "bg-white text-slate-800 ring-slate-200/70"
          }`}
        >
          <FormattedText text={message.content} />
        </div>
        {r && <Extras r={r} />}
      </div>
    </div>
  );
}
