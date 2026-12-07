"use client";

import { useRef, useState, type FormEvent } from "react";
import { Bot, Loader2, Send, User } from "lucide-react";
import { askMissionFollowup } from "@/lib/api";
import type { IndexedFrame, SecurityAlert } from "@/lib/types";

interface ChatQaTabProps {
  missionId: string;
  onSelectFrame: (frameId: string) => void;
}

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
  citedFrames?: IndexedFrame[];
  retrievedAlerts?: SecurityAlert[];
}

const STARTER_CHIPS = [
  "How many times did the blue truck appear?",
  "What happened at the main gate after midnight?",
  "List all objects spotted in this mission",
] as const;

export function ChatQaTab({ missionId, onSelectFrame }: ChatQaTabProps) {
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const msgCounterRef = useRef(0);

  async function submitQuestion(text: string) {
    const trimmed = text.trim();
    if (!trimmed || !missionId) return;

    msgCounterRef.current += 1;
    const userMsg: ChatMessage = {
      id: `u-${msgCounterRef.current}`,
      role: "user",
      text: trimmed,
    };
    setMessages((prev) => [...prev, userMsg]);
    setQuestion("");
    setIsLoading(true);
    setError(null);

    try {
      const res = await askMissionFollowup(missionId, trimmed);
      msgCounterRef.current += 1;
      const botMsg: ChatMessage = {
        id: `a-${msgCounterRef.current}`,
        role: "assistant",
        text: res.answer,
        citedFrames: res.cited_frames,
        retrievedAlerts: res.retrieved_alerts,
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to query follow-up Q&A."
      );
    } finally {
      setIsLoading(false);
    }
  }

  function handleSubmit(e: FormEvent) {
    e.preventDefault();
    void submitQuestion(question);
  }

  return (
    <div className="flex flex-col space-y-3">
      {/* Starter Prompt Chips */}
      <div className="flex flex-wrap gap-1.5">
        {STARTER_CHIPS.map((chip) => (
          <button
            key={chip}
            type="button"
            disabled={isLoading}
            onClick={() => void submitQuestion(chip)}
            className="rounded-full border border-slate-700/80 bg-slate-900 px-3 py-1 text-left text-[11px] text-cyan-300 transition hover:border-cyan-500/50 hover:bg-slate-800 disabled:opacity-50"
          >
            {chip}
          </button>
        ))}
      </div>

      {/* Chat Transcript */}
      <div className="max-h-80 min-h-[190px] space-y-3 overflow-y-auto rounded-xl border border-slate-800 bg-slate-950/80 p-3">
        {messages.length === 0 ? (
          <div className="flex h-40 flex-col items-center justify-center text-center text-xs text-slate-500">
            <Bot className="mb-2 h-6 w-6 text-cyan-500/60" />
            Ask a follow-up question grounded in SQLite counts, alerts, and FAISS keyframes.
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`rounded-lg border p-3 text-xs ${
                msg.role === "user"
                  ? "ml-6 border-cyan-500/30 bg-cyan-950/20 text-cyan-100"
                  : "mr-4 border-slate-800 bg-slate-900/75 text-slate-200"
              }`}
            >
              <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                {msg.role === "user" ? (
                  <>
                    <User className="h-3 w-3 text-cyan-400" />
                    Operator
                  </>
                ) : (
                  <>
                    <Bot className="h-3 w-3 text-emerald-400" />
                    Grounded Analyst
                  </>
                )}
              </div>
              <p className="whitespace-pre-wrap text-sm leading-relaxed">
                {msg.text}
              </p>

              {msg.citedFrames && msg.citedFrames.length > 0 && (
                <div className="mt-2.5 flex flex-wrap items-center gap-1.5 border-t border-slate-800 pt-2">
                  <span className="text-[10px] font-medium uppercase tracking-wider text-slate-400">
                    Cited Evidence:
                  </span>
                  {msg.citedFrames.map((cf) => (
                    <button
                      key={cf.frame_id}
                      type="button"
                      onClick={() => onSelectFrame(cf.frame_id)}
                      className="rounded-md border border-cyan-500/35 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-300 transition hover:bg-cyan-500/25"
                    >
                      {cf.frame_id} ({cf.clock_time})
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))
        )}

        {isLoading && (
          <div className="flex items-center gap-2 text-xs text-cyan-300">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            Retrieving SQLite + FAISS evidence...
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
          {error}
        </div>
      )}

      {/* Input Bar */}
      <form onSubmit={handleSubmit} className="flex gap-2">
        <input
          type="text"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Ask about entities, zones, timestamps, or alerts..."
          className="flex-1 rounded-lg border border-slate-700/80 bg-slate-900 px-3 py-2 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-cyan-500/60"
        />
        <button
          type="submit"
          disabled={isLoading || !question.trim()}
          className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-50"
        >
          <Send className="h-3.5 w-3.5" />
          Ask
        </button>
      </form>
    </div>
  );
}
