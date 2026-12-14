"use client";

import { useState, type FormEvent, type KeyboardEvent } from "react";

const MAX_CHARS = 1000;

export default function ChatInput({ disabled, onSubmit }: { disabled: boolean; onSubmit: (text: string) => void }) {
  const [value, setValue] = useState("");

  const send = (e?: FormEvent) => {
    e?.preventDefault();
    if (!value.trim() || disabled) return;
    onSubmit(value);
    setValue("");
  };

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  return (
    <form onSubmit={send} className="flex items-end gap-2">
      <label htmlFor="chat-input" className="sr-only">
        Your health question
      </label>
      <textarea
        id="chat-input"
        rows={1}
        maxLength={MAX_CHARS}
        value={value}
        onChange={(e) => setValue(e.target.value)}
        onKeyDown={onKeyDown}
        placeholder="Ask a health question (e.g. How can I lower my blood pressure?)"
        className="max-h-40 min-h-[46px] flex-1 resize-none rounded-xl border border-slate-300 bg-white px-4 py-3 text-sm shadow-sm outline-none placeholder:text-slate-400 focus:border-brand-600 focus:ring-2 focus:ring-brand-100"
      />
      <button
        type="submit"
        disabled={disabled || !value.trim()}
        className="h-[46px] rounded-xl bg-brand-700 px-5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-800 disabled:cursor-not-allowed disabled:bg-slate-300"
      >
        {disabled ? "Working…" : "Send"}
      </button>
    </form>
  );
}
