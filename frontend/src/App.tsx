import { useEffect, useState } from "react";
import { BarChart3, FileSearch, PanelLeftClose, PanelLeftOpen, ShieldAlert } from "lucide-react";
import { API_BASE } from "./config";
import type { HealthResponse } from "./types";
import { AgentAvatar } from "./components/icons/AgentAvatar";
import { EvidenceSynthesisView } from "./components/EvidenceSynthesisView";
import { EvaluationView } from "./components/EvaluationView";

type ActiveView = "synthesis" | "evaluation";

const FALLBACK_MODELS = [
  "openai/gpt-oss-120b",
  "openai/gpt-oss-20b",
  "qwen/qwen3.8-27b",
];

export function App() {
  const [view, setView] = useState<ActiveView>("synthesis");
  const [railOpen, setRailOpen] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [connected, setConnected] = useState(false);
  const [selectedModel, setSelectedModel] = useState("openai/gpt-oss-120b");

  useEffect(() => {
    let mounted = true;
    const poll = () => {
      fetch(`${API_BASE}/api/health`)
        .then((r) => {
          if (!r.ok) throw new Error("unhealthy");
          return r.json();
        })
        .then((h: HealthResponse) => {
          if (!mounted) return;
          setHealth(h);
          setConnected(true);
        })
        .catch(() => {
          if (mounted) setConnected(false);
        });
    };
    poll();
    const id = setInterval(poll, 15000);
    return () => {
      mounted = false;
      clearInterval(id);
    };
  }, []);

  const models = health?.models?.length ? health.models : FALLBACK_MODELS;

  return (
    <div className="min-h-screen flex flex-col bg-[#FAFAF9] text-[#18181B]">
      {/* Top Status Bar */}
      <header className="h-12 bg-[#FFFFFF] border-b border-[#E4E4E7] px-3 flex items-center justify-between gap-3 sticky top-0 z-40">
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={() => setRailOpen(!railOpen)}
            className="p-1.5 rounded hover:bg-[#F4F4F5] text-[#52525B] transition-colors"
            aria-label="Toggle navigation rail"
          >
            {railOpen ? <PanelLeftClose className="w-4 h-4" /> : <PanelLeftOpen className="w-4 h-4" />}
          </button>
          <AgentAvatar className="w-6 h-6 shrink-0" />
          <span className="text-sm font-semibold tracking-tight text-[#18181B] truncate">
            Sushruta Oncology Workstation
          </span>
          <span className="hidden md:inline-flex items-center gap-1.5 px-2 py-0.5 rounded border border-[#E4E4E7] bg-[#FAFAF9] text-[11px] text-[#52525B]">
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                connected ? "bg-[#0F766E]" : "bg-[#BE123C]"
              }`}
            />
            <span className="tabular-mono">
              {connected ? `API OK · ${health?.chunks_count ?? 0} chunks` : "API Offline"}
            </span>
          </span>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="flex items-center gap-1.5">
            <span className="hidden sm:inline text-[11px] font-medium text-[#71717A]">Model</span>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              className="tabular-mono text-xs bg-[#FAFAF9] border border-[#E4E4E7] rounded px-2 py-1 text-[#18181B] focus:outline-none focus:border-[#0F766E]"
            >
              {models.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>

          <span className="hidden lg:inline-flex items-center gap-1.5 px-2.5 py-1 rounded border border-[#FECDD3] bg-[#FFF1F2] text-[11px] font-medium text-[#BE123C]">
            <ShieldAlert className="w-3.5 h-3.5" />
            <span>Research Prototype Only — Not for Clinical Diagnosis</span>
          </span>
        </div>
      </header>

      {/* Workspace Body */}
      <div className="flex-1 flex min-h-0">
        {/* 240px Collapsible Left Rail */}
        {railOpen && (
          <aside className="w-[240px] shrink-0 bg-[#FFFFFF] border-r border-[#E4E4E7] p-3 flex flex-col justify-between">
            <div className="space-y-5">
              <div className="space-y-1">
                <span className="px-2 text-[10px] font-semibold uppercase tracking-wider text-[#71717A]">
                  Workspace
                </span>
                <button
                  type="button"
                  onClick={() => setView("synthesis")}
                  className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded text-xs font-medium transition-colors ${
                    view === "synthesis"
                      ? "bg-[#F0FDFA] text-[#0F766E] border border-[#99F6E4]"
                      : "text-[#52525B] hover:bg-[#FAFAF9] hover:text-[#18181B] border border-transparent"
                  }`}
                >
                  <FileSearch className="w-4 h-4 shrink-0" />
                  <span>Evidence Synthesis</span>
                </button>
                <button
                  type="button"
                  onClick={() => setView("evaluation")}
                  className={`w-full flex items-center gap-2.5 px-2.5 py-2 rounded text-xs font-medium transition-colors ${
                    view === "evaluation"
                      ? "bg-[#F0FDFA] text-[#0F766E] border border-[#99F6E4]"
                      : "text-[#52525B] hover:bg-[#FAFAF9] hover:text-[#18181B] border border-transparent"
                  }`}
                >
                  <BarChart3 className="w-4 h-4 shrink-0" />
                  <span>Evaluation & Failures</span>
                </button>
              </div>

              <div className="border-t border-[#E4E4E7] pt-4 space-y-2">
                <span className="px-2 text-[10px] font-semibold uppercase tracking-wider text-[#71717A]">
                  Corpus & Verifier
                </span>
                <div className="px-2 space-y-1.5 text-[11px] text-[#52525B]">
                  <div className="flex justify-between">
                    <span>Chunks</span>
                    <span className="tabular-mono text-[#18181B]">
                      {health?.chunks_count ?? "—"}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>BM25 Index</span>
                    <span className="tabular-mono text-[#0F766E]">
                      {health?.bm25_ready ? "ready" : "offline"}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Dense FAISS</span>
                    <span className="tabular-mono text-[#18181B]">
                      {health?.dense_ready ? "ready" : health?.dense_loading ? "loading" : "idle"}
                    </span>
                  </div>
                  <div className="pt-1">
                    <span className="block text-[10px] text-[#71717A]">Verifier Agent</span>
                    <span className="tabular-mono text-[11px] text-[#18181B]">
                      {health?.verifier_model || "openai/gpt-oss-120b"}
                    </span>
                  </div>
                </div>
              </div>
            </div>

            <div className="border-t border-[#E4E4E7] pt-3 px-2 text-[10px] leading-relaxed text-[#71717A]">
              Grounds every claim to verbatim chunk spans. See <span className="tabular-mono">DISCLAIMER.md</span>.
            </div>
          </aside>
        )}

        {/* Active View */}
        {view === "synthesis" ? (
          <EvidenceSynthesisView
            selectedModel={selectedModel}
            denseReady={Boolean(health?.dense_ready)}
          />
        ) : (
          <EvaluationView />
        )}
      </div>
    </div>
  );
}

export default App;
