import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import * as pdfjs from "pdfjs-dist";
import worker from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import "./index.css";
pdfjs.GlobalWorkerOptions.workerSrc = worker;

type Doc = { id: string; name: string; pages: number; status: string };
type Ev = { box: number[]; text: string; score: number };
type Source = { id: string; doc_id: string; page: number; score: number; modality: string; ranks: Record<string, number>; evidence: Record<string, Ev> };
type Result = { answer: string; sources: Source[]; status: string; warnings: string[]; latency_ms: number; retrieval_ms: number };
type View = { doc: string; page: number; boxes: [string, number[]][] };

async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch("/api" + url, init);
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `Request failed (${r.status}). Is the backend running?`);
  return r.json();
}
const line = "border-slate-300 dark:border-slate-700";
const btn = `rounded border ${line} px-3 py-1 text-sm disabled:opacity-40 hover:border-teal-600`;

function Viewer({ view, pages, go }: { view: View; pages: number; go: (p: number) => void }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [state, setState] = useState("Loading page…");
  useEffect(() => {
    let off = false;
    setState("Loading page…");
    const task = pdfjs.getDocument(`/api/documents/${view.doc}/file`);
    (async () => {
      const page = await (await task.promise).getPage(view.page);
      if (off) return;
      const viewport = page.getViewport({ scale: 1.6 }), c = canvas.current!;
      c.width = viewport.width; c.height = viewport.height;
      await page.render({ canvasContext: c.getContext("2d")!, viewport }).promise;
      if (!off) setState("");
    })().catch(e => !off && setState("Could not show page: " + e.message));
    return () => { off = true; task.destroy(); };
  }, [view.doc, view.page]);
  return <div>
    <div className="mb-2 flex items-center gap-3">
      <button className={btn} disabled={view.page <= 1} onClick={() => go(view.page - 1)}>Previous</button>
      <span className="text-sm">Page {view.page} of {pages}</span>
      <button className={btn} disabled={view.page >= pages} onClick={() => go(view.page + 1)}>Next</button>
    </div>
    {state && <p role="status">{state}</p>}
    <div className="relative bg-white shadow">
      <canvas ref={canvas} className="block w-full" />
      {!state && view.boxes.map(([mod, b]) => <div key={mod} title={`${mod} evidence`}
        className={`pointer-events-none absolute border-2 ${mod === "text" ? "border-amber-500 bg-amber-300/25" : "border-dashed border-teal-600 bg-teal-400/10"}`}
        style={{ left: `${b[0]*100}%`, top: `${b[1]*100}%`, width: `${(b[2]-b[0])*100}%`, height: `${(b[3]-b[1])*100}%` }} />)}
    </div>
  </div>;
}

function App() {
  const [docs, setDocs] = useState<Doc[]>([]), [picked, setPicked] = useState<string[]>([]);
  const [chat, setChat] = useState<{ q: string; r: Result }[]>([]), [view, setView] = useState<View>();
  const [q, setQ] = useState(""), [mode, setMode] = useState("hybrid");
  const [busy, setBusy] = useState(""), [error, setError] = useState("");
  const refresh = () => api<Doc[]>("/documents").then(setDocs);
  const run = async (label: string, fn: () => Promise<unknown>) => {
    setBusy(label); setError("");
    try { await fn(); } catch (e) { setError((e as Error).message); }
    setBusy("");
  };
  useEffect(() => { run("Loading documents…", refresh); }, []);
  const upload = (f: File) => run(`Indexing ${f.name}…`, async () => {
    const body = new FormData(); body.append("file", f);
    const d = await api<Doc>("/documents", { method: "POST", body });
    await refresh(); setPicked(p => [...new Set([...p, d.id])]); setView({ doc: d.id, page: 1, boxes: [] });
  });
  const remove = (id: string) => run("Deleting…", async () => {
    await api(`/documents/${id}`, { method: "DELETE" });
    setPicked(p => p.filter(x => x !== id)); setView(v => v?.doc === id ? undefined : v); setChat([]); await refresh();
  });
  const ask = () => run("Searching your documents…", async () => {
    const r = await api<Result>("/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ question: q, document_ids: picked, mode }) });
    setChat(c => [...c, { q, r }]); setQ("");
  });
  const open = (s: Source) => setView({ doc: s.doc_id, page: s.page, boxes: Object.entries(s.evidence).map(([m, e]) => [m, e.box]) });

  return <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-900 dark:text-slate-100 lg:grid lg:grid-cols-[16rem_1fr_minmax(0,34rem)]">
    <aside className={`border-b lg:border-r ${line} p-4`}>
      <h1 className="mb-4 text-xl font-semibold">VisRAG</h1>
      <label className={`${btn} block cursor-pointer text-center focus-within:ring-2`}>Upload PDF
        <input type="file" accept="application/pdf" className="sr-only" disabled={!!busy} onChange={e => { const f = e.target.files?.[0]; if (f) upload(f); e.target.value = ""; }} />
      </label>
      {!docs.length && <p className="mt-4 text-sm opacity-70">No documents yet. Upload a PDF to start.</p>}
      {docs.map(d => <div key={d.id} className={`border-b ${line} py-3 text-sm`}>
        <label className="flex gap-2 break-all"><input type="checkbox" checked={picked.includes(d.id)} onChange={() => setPicked(p => p.includes(d.id) ? p.filter(x => x !== d.id) : [...p, d.id])} />{d.name}</label>
        <div className="mt-1 flex justify-between opacity-70">
          <span>{d.pages} pages, {d.status === "ready" ? "indexed" : "text only"}</span>
          <span className="flex gap-2"><button onClick={() => setView({ doc: d.id, page: 1, boxes: [] })}>View</button><button disabled={!!busy} onClick={() => remove(d.id)}>Delete</button></span>
        </div>
      </div>)}
    </aside>
    <main className="flex flex-col p-4">
      <div className="flex-1">
        {!chat.length && <p className="opacity-70">Select documents, then ask about their text, tables or charts.</p>}
        {chat.map(({ q, r }, i) => <article key={i} className={`mb-6 border-b ${line} pb-4`}>
          <h2 className="font-semibold">{q}</h2>
          <p className="my-2 whitespace-pre-wrap">{r.answer ? r.answer.split(/(\[S\d+\])/).map((part, j) => {
            const s = r.sources.find(x => part === `[${x.id}]`);
            return s ? <button key={j} className="text-teal-600 underline" onClick={() => open(s)}>{part}</button> : part;
          }) : r.sources.length ? "Generation unavailable. The retrieved evidence is below." : "No evidence found. Try other words or another mode."}</p>
          {r.status === "uncited" && <p className="text-sm text-amber-600">This answer cites no source. Check the evidence.</p>}
          {r.warnings.map(w => <p key={w} className="text-sm text-amber-600">{w}</p>)}
          <p className="text-sm opacity-60">Retrieval {r.retrieval_ms} ms, total {r.latency_ms} ms</p>
          {r.sources.map(s => <button key={s.id} onClick={() => open(s)} className={`mt-2 flex w-full gap-3 rounded border ${line} p-2 text-left text-sm hover:border-teal-600`}>
            <img src={`/api/documents/${s.doc_id}/pages/${s.page}/thumb`} alt="" className="h-20 w-16 object-contain bg-white" />
            <span className="min-w-0"><b>{s.id}: page {s.page}</b> ({s.modality})<br />
              {docs.find(d => d.id === s.doc_id)?.name}<br />
              <span className="opacity-60">RRF {s.score.toFixed(4)}; {Object.entries(s.ranks).map(([m, n]) => `${m} rank ${n}`).join(", ")}</span>
              <span className="line-clamp-2">{s.evidence.text?.text}</span></span>
          </button>)}
        </article>)}
      </div>
      {busy && <p role="status" className="py-2">{busy}</p>}
      {error && <p role="alert" className="py-2 text-red-600">{error}</p>}
      <form className="sticky bottom-0 flex flex-wrap gap-2 bg-inherit py-2" onSubmit={e => { e.preventDefault(); ask(); }}>
        <select aria-label="Retrieval mode" className={`${btn} bg-white dark:bg-slate-800`} value={mode} onChange={e => setMode(e.target.value)}>
          <option value="hybrid">Hybrid</option><option value="text">Text</option><option value="visual">Visual</option>
        </select>
        <input aria-label="Question" className={`min-w-40 flex-1 rounded border ${line} bg-white px-3 py-2 dark:bg-slate-800`} placeholder="Ask a question" value={q} onChange={e => setQ(e.target.value)} />
        <button className={btn} disabled={!!busy || !q.trim() || !picked.length}>Ask</button>
      </form>
    </main>
    <section className={`border-t lg:border-l ${line} p-4 lg:sticky lg:top-0 lg:h-screen lg:overflow-auto`}>
      {view ? <Viewer view={view} pages={docs.find(d => d.id === view.doc)?.pages ?? 1} go={page => setView({ doc: view.doc, page, boxes: [] })} />
        : <p className="opacity-70">Open a document or citation to see the page here.</p>}
    </section>
  </div>;
}
createRoot(document.getElementById("root")!).render(<App />);
