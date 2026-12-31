import { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ServerDown, analyseLeakage, embedPayload, encodeOwner, extractPayload, fetchWorkedExamples, measureCapacity, measureRobustness, measureRuntime, previewMsa, recover, recoverAutomatically, runBatch, simulateAttack } from "./api";
import type { AttackResult, BatchReport, CapacityReport, Job, Leakage, Coding, Predictor, Rect, Recovery, RobustnessReport, RuntimeReport, Share, Threshold, WorkedExamples } from "./types";

const steps = ["Owner", "Data hider", "Receiver", "Analysis", "Batch tables", "Worked examples", "Summary"];
// Batch tables (4) and Worked examples (5) are hidden from the nav to keep the demo simple.
// Their panels still exist; remove an index from this set to show that tab again.
const hiddenSteps = new Set([4, 5]);
// Analysis shows only share entropy and the metrics table. Set to true to bring back the
// leakage, runtime, capacity and robustness panels.
const showAdvancedAnalysis: boolean = false;
const visibleSteps = steps.map((name, index) => ({ name, index })).filter((s) => !hiddenSteps.has(s.index));
const predictorLabels: Record<Predictor, string> = { edge_directed: "Edge-directed", bilinear: "Bilinear", med: "MED", rcan_style: "RCAN-style", two_pass: "Two-pass", rcan: "RCAN", rcan2: "RCAN two-pass", auto: "Automatic" };
const msaLabels: Record<Job["msaMode"], string> = { manual: "Marked by hand", auto_texture: "Automatic: texture", auto_edge: "Automatic: edges", auto_saliency: "Automatic: standout area" };
const stageTitles: Record<number, string> = { 1: "Small preview", 2: "Box hidden", 3: "Exact original" };
const MAX_SHARES = 8;

function App() {
  const [active, setActive] = useState(0);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [seed, setSeed] = useState(123);
  const [predictor, setPredictor] = useState<Predictor>("rcan2");
  const [msaMode, setMsaMode] = useState<Job["msaMode"]>("manual");
  const [coding, setCoding] = useState<Coding>("areas");
  const [inpainting, setInpainting] = useState<"telea" | "contextual" | "lama">("telea");
  const [rect, setRect] = useState<Rect>({ top: 300, left: 300, height: 60, width: 40 });
  const [job, setJob] = useState<Job | null>(null);
  const [recovery, setRecovery] = useState<Recovery | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [selectedShare, setSelectedShare] = useState(0);
  const [subset, setSubset] = useState<number[]>([0, 1, 2]);
  const [scheme, setScheme] = useState<Threshold>({ r: 3, n: 4 });
  const [payload, setPayload] = useState("");
  const [extracted, setExtracted] = useState("");
  const [attack, setAttack] = useState<AttackResult | null>(null);
  const [attackType, setAttackType] = useState("one_pixel");
  const [leakage, setLeakage] = useState<Leakage | null>(null);
  const [heldPair, setHeldPair] = useState<number[]>([0, 1]);
  const [runtime, setRuntime] = useState<RuntimeReport | null>(null);
  const [capacityCurve, setCapacityCurve] = useState<CapacityReport | null>(null);
  const [robustness, setRobustness] = useState<RobustnessReport | null>(null);
  const [batch, setBatch] = useState<BatchReport | null>(null);
  const [batchPredictor, setBatchPredictor] = useState<Predictor>("med");
  const [worked, setWorked] = useState<WorkedExamples | null>(null);
  const [msaSaliency, setMsaSaliency] = useState<string | null>(null);

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setPreview(url);
    clearResults();
    setJob(null);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  // Adaptive modes keep the rectangle's size but let the server pick its position,
  // so show that position as soon as the mode, image, or size changes.
  useEffect(() => {
    if (!file) return;
    if (msaMode === "manual") {
      setMsaSaliency(null);
      return;
    }
    let cancelled = false;
    previewMsa(file, msaMode, rect)
      .then((placed) => {
        if (cancelled) return;
        setMsaSaliency(placed.saliency);
        setRect({ top: placed.top, left: placed.left, height: placed.height, width: placed.width });
      })
      .catch((value) => { if (!cancelled) setFailure(value); });
    return () => { cancelled = true; };
  }, [file, msaMode, rect.height, rect.width]);

  const capacity = useMemo(() => {
    const area = rect.height * rect.width;
    const estimatedBytes = area + 8;
    return { area, estimatedBytes, status: area < 95000 ? "sufficient" : "review" };
  }, [rect]);

  function setFailure(value: unknown) {
    if (value === "" || value == null) {
      setError("");
      setMessage("");
      return;
    }
    setError(value instanceof Error ? value.message : "Something went wrong");
    setMessage("");
  }

  function clearResults() {
    setRecovery(null); setAttack(null); setExtracted("");
    setLeakage(null); setRuntime(null); setCapacityCurve(null); setRobustness(null);
  }

  function openTab(index: number) {
    setFailure("");
    setActive(index);
  }

  useEffect(() => { window.scrollTo(0, 0); }, [active]);

  useEffect(() => {
    if (!message || busy) return;
    const timer = window.setTimeout(() => setMessage(""), 4000);
    return () => window.clearTimeout(timer);
  }, [message, busy]);

  function applyScheme(next: Threshold) {
    setScheme(next);
    setSubset(Array.from({ length: next.r }, (_, index) => index));
    setHeldPair(Array.from({ length: Math.max(0, next.r - 1) }, (_, index) => index));
  }

  function setShares(count: number) {
    const n = Math.max(2, Math.min(MAX_SHARES, Math.round(count || 2)));
    applyScheme({ r: Math.min(scheme.r, n), n });
  }

  function setThreshold(value: number) {
    applyScheme({ ...scheme, r: Math.max(2, Math.min(scheme.n, Math.round(value || 2))) });
  }

  // The Owner picker proposes a scheme; only an encoded job makes it real, so every
  // other step reads the threshold from the job it is acting on.
  const applied = job ? job.threshold : scheme;

  async function createShares() {
    if (!file) return setFailure("Upload an image first");
    setBusy(true); setFailure(""); setMessage(`Creating ${scheme.n} shares…`);
    try {
      const result = await encodeOwner(file, seed, predictor, rect, msaMode, inpainting, scheme.r, scheme.n, coding);
      setJob(result);
      if (result.msaRect) setRect(result.msaRect);
      applyScheme(result.threshold);
      clearResults(); setSelectedShare(0);
      setActive(1); setMessage(`${result.threshold.n} shares created. Any ${result.threshold.r} of them can bring the image back.`);
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  // Selecting one share past the threshold swaps out the oldest pick instead of
  // failing, so demonstrating a withheld share stays a single click.
  function toggleShare(index: number) {
    setSubset((current) => current.includes(index)
      ? current.filter((value) => value !== index)
      : [...current.slice(Math.max(0, current.length - applied.r + 1)), index]);
  }

  async function doRecover(stage: number) {
    if (!job) return setFailure("Create shares first");
    if (subset.length !== applied.r) return setFailure(`Pick ${applied.r} shares first`);
    setBusy(true); setFailure(""); setMessage(`Getting Stage ${stage} back…`);
    try {
      const result = await recover(job.jobId, stage, subset);
      setRecovery(result);
      setMessage("");
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  async function doAutoRecover(stage: number) {
    if (!job) return setFailure("Create shares first");
    setBusy(true); setFailure(""); setMessage("Checking every share…");
    try {
      const result = await recoverAutomatically(job.jobId, stage);
      setRecovery(result);
      setSubset((result.usedIndexes ?? []).slice(0, applied.r));
      setMessage("");
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  async function runAttack() {
    if (!job) return setFailure("Create shares first");
    setBusy(true); setFailure(""); setMessage("Running the attack…");
    try {
      const result = await simulateAttack(job.jobId, attackType);
      setAttack(result);
      setMessage("");
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  async function runLeakage() {
    if (!job) return setFailure("Create shares first");
    if (heldPair.length !== applied.r - 1) return setFailure(`Select exactly ${applied.r - 1} shares for the attacker`);
    setBusy(true); setFailure(""); setMessage(`Enumerating every secret byte consistent with ${applied.r - 1} shares…`);
    try {
      const result = await analyseLeakage(job.jobId, heldPair);
      setLeakage(result);
      setMessage(result.verdict);
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  async function runRuntime() {
    if (!job) return setFailure("Create shares first");
    setBusy(true); setFailure(""); setMessage("Timing the pipeline and fitting the paper's complexity models…");
    try {
      const result = await measureRuntime(job.jobId);
      setRuntime(result);
      setMessage(result.verdict);
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  async function runCapacity() {
    if (!job) return setFailure("Create shares first");
    setBusy(true); setFailure(""); setMessage("Re-encoding this image at eleven protected areas…");
    try {
      const result = await measureCapacity(job.jobId);
      setCapacityCurve(result);
      setMessage(result.verdict);
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  async function runRobustness() {
    if (!job) return setFailure("Create shares first");
    setBusy(true); setFailure(""); setMessage("Damaging every subset of this job's shares…");
    try {
      const result = await measureRobustness(job.jobId);
      setRobustness(result);
      setMessage(result.verdict);
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  // The batch tables run the bundled corpus rather than the uploaded image, so a
  // result stays meaningful across owner runs and needs no job.
  async function runBatchTables() {
    setBusy(true); setFailure(""); setMessage("Running all eight bundled images through the full pipeline…");
    try {
      const result = await runBatch(batchPredictor);
      setBatch(result);
      setMessage(result.verdict);
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  // Figures 5 and 6 are fixed constants, so this re-runs in milliseconds and, like the
  // corpus table, needs neither an uploaded image nor an owner job.
  async function loadWorkedExamples() {
    setBusy(true); setFailure(""); setMessage("Re-running the paper's Figures 5 and 6 through this implementation…");
    try {
      const result = await fetchWorkedExamples();
      setWorked(result);
      setMessage(result.verdict);
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  useEffect(() => {
    if (active === 5 && worked === null) void loadWorkedExamples();
  }, [active]);

  // An attacker must hold fewer than r shares for the enumeration to be meaningful,
  // so the picker is capped at r-1 - one more click replaces the oldest pick.
  function toggleHeld(index: number) {
    setLeakage(null);
    setHeldPair((current) => current.includes(index)
      ? current.filter((value) => value !== index)
      : [...current.slice(Math.max(0, current.length - applied.r + 2)), index]);
  }

  async function doEmbed() {
    if (!job) return;
    setBusy(true); setFailure("");
    try {
      const result = await embedPayload(job.jobId, selectedShare, payload);
      setJob({ ...job, shares: job.shares.map((share) => share.index === selectedShare ? result.share : share) });
      setExtracted("");
      setMessage(`Note hidden in Share ${selectedShare + 1}`);
    } catch (value) { setFailure(value); } finally { setBusy(false); }
  }

  async function doExtract() {
    if (!job) return;
    setBusy(true); setFailure("");
    try { const result = await extractPayload(job.jobId, selectedShare); setExtracted(result.payload); } catch (value) { setExtracted(""); setFailure(value instanceof ServerDown ? value : new Error(`Share ${selectedShare + 1} has no note that can be read. Hide a note in it first.`)); } finally { setBusy(false); }
  }

  return <div className="app-shell">
    <header className="site-nav"><div className="nav-inner">
      <div className="brand-lockup"><img className="brand-mark" src="/icon.svg" alt="" /><h1>Progressive Secret Image Sharing</h1></div>
      <nav className="workflow-nav">{visibleSteps.map(({ name, index }) => <button key={name} className={active === index ? "nav-item active" : "nav-item"} onClick={() => openTab(index)}>{name}</button>)}</nav>
    </div></header>
    <main className="main-content">
      {message && <div className="toast success" role="status">{message}</div>}
      {error && <div className="toast error" role="alert">{error}<button onClick={() => setError("")}>Close</button></div>}
      <AnimatePresence mode="wait">
        {active === 0 && <motion.div key="owner" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}><Owner coding={coding} setCoding={setCoding} file={file} setFile={setFile} preview={preview} rect={rect} setRect={setRect} seed={seed} setSeed={setSeed} predictor={predictor} setPredictor={setPredictor} msaMode={msaMode} setMsaMode={setMsaMode} inpainting={inpainting} setInpainting={setInpainting} scheme={scheme} setThreshold={setThreshold} setShares={setShares} capacity={capacity} busy={busy} createShares={createShares} job={job} msaSaliency={msaSaliency} /></motion.div>}
        {active === 1 && <motion.div key="hider" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}><DataHider job={job} selectedShare={selectedShare} setSelectedShare={(index: number) => { setSelectedShare(index); setExtracted(""); }} payload={payload} setPayload={setPayload} extracted={extracted} doEmbed={doEmbed} doExtract={doExtract} busy={busy} /></motion.div>}
        {active === 2 && <motion.div key="receiver" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}><Receiver job={job} recovery={recovery} doRecover={doRecover} doAutoRecover={doAutoRecover} busy={busy} subset={subset} toggleShare={toggleShare} /></motion.div>}
        {active === 3 && <motion.div key="analysis" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}><Analysis job={job} leakage={leakage} heldPair={heldPair} toggleHeld={toggleHeld} runLeakage={runLeakage} runtime={runtime} runRuntime={runRuntime} capacityCurve={capacityCurve} runCapacity={runCapacity} robustness={robustness} runRobustness={runRobustness} busy={busy} /></motion.div>}
        {active === 4 && <motion.div key="batch" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}><BatchTables batch={batch} predictor={batchPredictor} setPredictor={setBatchPredictor} runBatch={runBatchTables} busy={busy} /></motion.div>}
        {active === 5 && <motion.div key="worked" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}><WorkedExamplesPanel worked={worked} run={loadWorkedExamples} busy={busy} /></motion.div>}
        {active === 6 && <motion.div key="summary" initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ duration: 0.12 }}><Summary job={job} attack={attack} attackType={attackType} setAttackType={(value) => { setAttackType(value); setAttack(null); }} runAttack={runAttack} busy={busy} /></motion.div>}
      </AnimatePresence>
    </main>
  </div>;
}

function Owner(props: any) {
  const { coding, setCoding, file, setFile, preview, rect, setRect, predictor, setPredictor, msaMode, setMsaMode, inpainting, setInpainting, scheme, setThreshold, setShares, busy, createShares, job, msaSaliency } = props;
  return <section>
    <div className="page-heading"><div><h2>Protect an image</h2><p>Upload an image, mark the private box, and create the shares.</p></div><div className="requirement-chip">Any {scheme.r} of {scheme.n} shares</div></div>
    <div className="owner-grid">
      <div className="panel canvas-panel">
        <div className="panel-header"><div><strong>Image</strong><span>Drag on it to mark the private box</span></div><label className="upload-button">{file ? "Replace image" : "Upload image"}<input type="file" accept="image/png,image/jpeg" onChange={(event) => setFile(event.target.files?.[0] ?? null)} /></label></div>
        <ImageSelector image={preview ?? (job?.original ?? null)} rect={rect} setRect={setRect} />
        {msaSaliency && <div className="saliency-note"><div className="panel-header"><div><strong>Why the box is here</strong><span>Brighter areas stand out more</span></div></div><img className="saliency-map" src={msaSaliency} alt="Map showing where the box was placed" /></div>}
      </div>
      <div className="panel config-panel">
        <div className="panel-header"><div><strong>Settings</strong></div></div>
        <div className="field-grid">
          <label className="field-label">Number of shares<input type="number" min={2} max={MAX_SHARES} value={scheme.n} onChange={(event) => setShares(Number(event.target.value))} /></label>
          <label className="field-label">Shares needed<input type="number" min={2} max={scheme.n} value={scheme.r} onChange={(event) => setThreshold(Number(event.target.value))} /></label>
          <label className="field-label">Private box<select value={msaMode} onChange={(event) => setMsaMode(event.target.value)}><option value="manual">I mark it</option><option value="auto_texture">Automatic: texture</option><option value="auto_edge">Automatic: edges</option><option value="auto_saliency">Automatic: standout area</option></select></label>
          <label className="field-label">Hole filling<select value={inpainting} onChange={(event) => setInpainting(event.target.value)}><option value="telea">Telea</option><option value="contextual">Contextual</option><option value="lama">LaMa</option></select></label>
          <label className="field-label">Guessing method<select value={predictor} onChange={(event) => setPredictor(event.target.value)}><option value="rcan2">RCAN two-pass</option><option value="rcan">RCAN</option><option value="edge_directed">Edge-directed</option><option value="bilinear">Bilinear</option><option value="med">MED</option><option value="two_pass">Two-pass</option><option value="auto">Automatic (best one)</option></select></label>
          <label className="field-label">Huffman tables<select value={coding} onChange={(event) => setCoding(event.target.value)}><option value="areas">By area</option><option value="single">One table</option></select></label>
          <button className="primary-button" disabled={busy || !file} onClick={createShares}>{busy ? "Creating shares…" : "Create shares"}</button>
        </div>
      </div>
    </div>
    {job && <OwnerResults job={job} />}
  </section>;
}

function ImageSelector({ image, rect, setRect }: { image: string | null; rect: Rect; setRect: (rect: Rect) => void }) {
  const ref = useRef<HTMLDivElement>(null); const operation = useRef<{ mode: "draw" | "move" | "resize"; corner?: string; start: { x: number; y: number }; initial: Rect } | null>(null);
  function point(event: React.PointerEvent) { const box = ref.current?.getBoundingClientRect(); if (!box) return null; return { x: Math.max(0, Math.min(512, ((event.clientX - box.left) / box.width) * 512)), y: Math.max(0, Math.min(512, ((event.clientY - box.top) / box.height) * 512)) }; }
  function down(event: React.PointerEvent) { if (!image) return; const p = point(event); if (!p) return; const inside = p.x >= rect.left && p.x <= rect.left + rect.width && p.y >= rect.top && p.y <= rect.top + rect.height; operation.current = { mode: inside ? "move" : "draw", start: p, initial: rect }; (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId); if (!inside) setRect({ top: Math.round(p.y), left: Math.round(p.x), height: 1, width: 1 }); }
  function resizeDown(event: React.PointerEvent, corner: string) { if (!image) return; const p = point(event); if (!p) return; event.stopPropagation(); operation.current = { mode: "resize", corner, start: p, initial: rect }; (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId); }
  function move(event: React.PointerEvent) { const op = operation.current; if (!op) return; const p = point(event); if (!p) return; const dx = p.x - op.start.x; const dy = p.y - op.start.y; if (op.mode === "draw") { setRect({ top: Math.round(Math.min(op.start.y, p.y)), left: Math.round(Math.min(op.start.x, p.x)), height: Math.max(1, Math.round(Math.abs(dy))), width: Math.max(1, Math.round(Math.abs(dx))) }); return; } if (op.mode === "move") { setRect({ ...op.initial, top: Math.round(Math.max(0, Math.min(512 - op.initial.height, op.initial.top + dy))), left: Math.round(Math.max(0, Math.min(512 - op.initial.width, op.initial.left + dx))) }); return; } const r = op.initial; const corner = op.corner ?? ""; const right = r.left + r.width; const bottom = r.top + r.height; const nextLeft = corner.includes("left") ? Math.max(0, Math.min(right - 1, r.left + dx)) : r.left; const nextTop = corner.includes("top") ? Math.max(0, Math.min(bottom - 1, r.top + dy)) : r.top; const nextRight = corner.includes("right") ? Math.min(512, Math.max(r.left + 1, right + dx)) : right; const nextBottom = corner.includes("bottom") ? Math.min(512, Math.max(r.top + 1, bottom + dy)) : bottom; setRect({ left: Math.round(nextLeft), top: Math.round(nextTop), width: Math.round(nextRight - nextLeft), height: Math.round(nextBottom - nextTop) }); }
  function up() { operation.current = null; }
  return <div className={image ? "image-stage ready" : "image-stage"} ref={ref} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>{image ? <img src={image} alt="Uploaded grayscale image" /> : <div className="empty-canvas"><strong>Upload an image to start</strong><span>PNG or JPG</span></div>}{image && <div className={`msa-veil${rect.top < 44 ? " tag-below" : ""}${rect.left > 340 ? " tag-right" : ""}`} style={{ left: `${rect.left / 5.12}%`, top: `${rect.top / 5.12}%`, width: `${rect.width / 5.12}%`, height: `${rect.height / 5.12}%` }}><span>Private box {rect.width} × {rect.height}</span><i className="handle top-left" onPointerDown={(event) => resizeDown(event, "top-left")} /><i className="handle top-right" onPointerDown={(event) => resizeDown(event, "top-right")} /><i className="handle bottom-left" onPointerDown={(event) => resizeDown(event, "bottom-left")} /><i className="handle bottom-right" onPointerDown={(event) => resizeDown(event, "bottom-right")} /></div>}</div>;
}

function OwnerResults({ job }: { job: Job }) {
  const facts = [
    ["To recover", `Any ${job.threshold.r} of ${job.threshold.n} shares`],
    ["Private box", msaLabels[job.msaMode]],
    ["Guessing method", predictorLabels[job.predictor]],
    ["Free space for notes", `${Number(job.stats.free_bytes).toLocaleString()} bytes`],
    ["Bits per pixel", Number(job.stats.bpp_free).toFixed(2)],
  ];
  return <div className="results-section">
    <div className="section-heading"><h3>Your shares</h3></div>
    <div className="facts">{facts.map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div>
    <div className="share-grid">{job.shares.map((share) => <div className="share-card" key={share.index}><img src={share.image} alt={share.label} /><div>{share.label}<span className={share.valid ? "valid-text" : "invalid-text"}>{share.valid ? "Good" : "Changed"}</span></div></div>)}</div>
    <div className="section-heading"><h3>What the receiver will get</h3></div>
    <div className="preview-row"><PreviewCard title="Stage 1: small preview" image={job.lr} /><PreviewCard title="Stage 2: box hidden" image={job.masked} /><PreviewCard title="Stage 3: exact original" image={job.original} /></div>
    {job.predictorCandidates.length > 0 && <div className="panel predictor-evidence"><div className="panel-header"><div><strong>Automatic choice</strong><span>The smallest size wins</span></div></div><div className="table-wrap"><table><thead><tr><th>Method</th><th>Size (bits)</th><th>Chosen</th></tr></thead><tbody>{job.predictorCandidates.map((candidate) => <tr key={candidate.method}><td>{predictorLabels[candidate.method]}</td><td>{candidate.bit_length.toLocaleString()}</td><td>{candidate.method === job.predictor ? "Yes" : ""}</td></tr>)}</tbody></table></div></div>}
  </div>;
}

function PreviewCard({ title, image }: { title: string; image: string }) { return <div className="preview-card"><img src={image} alt={title} /><span>{title}</span></div> }

function DataHider({ job, selectedShare, setSelectedShare, payload, setPayload, extracted, doEmbed, doExtract, busy }: any) {
  return <section>
    <div className="page-heading"><div><h2>Hide a note in a share</h2><p>The note goes into the free space. The image is not changed.</p></div></div>
    {!job ? <EmptyState text="Create shares on the Owner tab first." /> : <div className="two-column">
      <div className="panel"><div className="panel-header"><div><strong>Pick a share</strong></div></div><div className="share-picker">{job.shares.map((share: any) => <button className={selectedShare === share.index ? "share-option selected" : "share-option"} onClick={() => setSelectedShare(share.index)} key={share.index}><img src={share.image} alt="" /><span>{share.label}</span><small className={share.valid ? "" : "changed"}>{share.valid ? "Good" : "Changed"}</small></button>)}</div></div>
      <div className="panel form-panel">
        <label className="field-label">Your note<textarea value={payload} onChange={(event) => setPayload(event.target.value)} placeholder="Example: Report No. 45, 26 Nov" /></label>
        <div className="capacity-box"><div><span>Free space</span><strong>{Number(job.stats.free_bytes).toLocaleString()} bytes</strong></div><div><span>Note size</span><strong>{new TextEncoder().encode(payload).length} bytes</strong></div></div>
        <div className="button-row"><button className="primary-button" disabled={busy || !payload} onClick={doEmbed}>Hide note</button><button className="secondary-button" disabled={busy} onClick={doExtract}>Read note</button></div>
        {extracted && <div className="extracted-box"><span>Note found in Share {selectedShare + 1}</span><strong>{extracted}</strong></div>}
      </div>
    </div>}
  </section>;
}

function Receiver({ job, recovery, doRecover, doAutoRecover, busy, subset, toggleShare }: any) {
  const threshold: Threshold = job?.threshold ?? { r: 3, n: 4 };
  const ready = subset.length === threshold.r;
  return <section>
    <div className="page-heading"><div><h2>Get the image back</h2><p>Pick {threshold.r} shares, then pick a stage.</p></div><div className="requirement-chip">Any {threshold.r} of {threshold.n} shares</div></div>
    {!job ? <EmptyState text="Create shares on the Owner tab first." /> : <div className="receiver-grid">
      <div className="receiver-steps">
        <div className="panel">
          <div className="panel-header"><div><strong>Pick shares</strong><span>Click a share to select or remove it</span></div><b className="subset-count">{subset.length} of {threshold.r} selected</b></div>
          <div className="share-picker">{job.shares.map((share: any) => <button key={share.index} aria-pressed={subset.includes(share.index)} className={subset.includes(share.index) ? "share-option selected" : "share-option unused"} onClick={() => toggleShare(share.index)} disabled={busy}><img src={share.image} alt="" /><span>{share.label}</span><small className={share.valid ? "" : "changed"}>{share.valid ? "Good" : "Changed"}</small></button>)}</div>
        </div>
        <div className="panel">
          <div className="panel-header"><div><strong>Pick a stage</strong><span>{ready ? "Each stage shows a little more" : `Pick ${threshold.r} shares first`}</span></div></div>
          <div className="stage-grid">{[1, 2, 3].map((stage) => <button key={stage} className={recovery?.stage === stage ? "stage-card selected" : "stage-card"} onClick={() => doRecover(stage)} disabled={busy || !ready}><span>Stage {stage}</span><strong>{stageTitles[stage]}</strong></button>)}</div>
        </div>
        <div className="panel auto-recovery-banner"><div><strong>Automatic recovery</strong><span>Checks every share and uses {threshold.r} good ones</span></div><button className="secondary-button" disabled={busy} onClick={() => doAutoRecover(recovery?.stage ?? 3)}>Run automatic recovery</button></div>
      </div>
      <div className="panel recovery-panel">
        <div className="result-label">{recovery ? stageTitles[recovery.stage] : "Result"}</div>
        {recovery ? <><div className="result-frame"><img className={recovery.stage === 1 ? "half" : ""} src={recovery.image} alt={stageTitles[recovery.stage]} /></div><div className="exact-result"><strong className={recovery.exact ? "" : "no"}>{recovery.stage === 3 ? "Exact match" : "Correct"}: {recovery.exact ? "yes" : "no"}</strong><span>{recovery.width} × {recovery.height} pixels{recovery.usedIndexes ? `, from shares ${recovery.usedIndexes.map((index: number) => index + 1).join(", ")}` : ""}</span></div></> : <div className="result-frame empty">The image will show here.</div>}
      </div>
    </div>}
  </section>;
}

function Analysis({ job, leakage, heldPair, toggleHeld, runLeakage, runtime, runRuntime, capacityCurve, runCapacity, robustness, runRobustness, busy }: {
  job: Job | null;
  leakage: Leakage | null;
  heldPair: number[];
  toggleHeld: (index: number) => void;
  runLeakage: () => void;
  runtime: RuntimeReport | null;
  runRuntime: () => void;
  capacityCurve: CapacityReport | null;
  runCapacity: () => void;
  robustness: RobustnessReport | null;
  runRobustness: () => void;
  busy: boolean;
}) {
  const data = job?.metrics.map((row) => ({ name: `Share ${row.share}`, entropy: row.entropy, correlation: (row.horizontalCorrelation + row.verticalCorrelation) / 2 })) ?? [];
  const threshold: Threshold = job?.threshold ?? { r: 3, n: 4 };
  const heldCount = threshold.r - 1;
  const histogram = leakage?.histogram.map((bin) => ({ byte: bin.byte, likelihood: bin.share * 100 })) ?? [];
  const worstCase = leakage ? Math.round(1 / leakage.maxCandidateProbability) : 0;
  const phases = runtime ? [
    ...Object.entries(runtime.current.ownerPhasesMs).map(([name, ms]) => ({ name, ms, side: "owner" })),
    ...Object.entries(runtime.current.stagesMs).map(([name, value]) => ({ name, ms: value.mean, side: "receiver" })),
  ] : [];
  const scaling = runtime?.scaling.rows.map((row) => ({ ...row, stage3MsPerKpx: (row.stage3_ms * 1000) / row.pixels })) ?? [];
  const envelope = capacityCurve?.rows.filter((row) => row.fits) ?? [];
  const peakRate = Math.max(...envelope.map((row) => row.bppPaper ?? 0), 0);
  const aboveClaim = Math.max(...envelope.filter((row) => (row.bppFree ?? 0) >= (capacityCurve?.claimBpp ?? 5)).map((row) => row.protectedPercent), 0);
  const exactPoints = envelope.filter((row) => row.exact).length;
  const damage = robustness?.rows.map((row) => ({ label: `${row.damaged} damaged`, exact: row.exact, refused: row.refused, missed: row.missed })) ?? [];
  const inScopeTotal = (robustness?.rows ?? []).reduce((sum, row) => sum + row.inScope, 0);
  const missedTotal = (robustness?.rows ?? []).reduce((sum, row) => sum + row.missed, 0);
  const outOfScopeTotal = (robustness?.rows ?? []).reduce((sum, row) => sum + row.outOfScope, 0);
  const cleanRejectedTotal = (robustness?.rows ?? []).reduce((sum, row) => sum + row.cleanRejected, 0);
  const stopsAt = robustness?.rows.find((row) => row.refused > 0)?.damaged ?? null;
  return <section>
    <div className="page-heading"><div><h2>Do the shares look like noise?</h2><p>Entropy close to 8 means a share looks completely random and shows nothing about the image.</p></div></div>
    {!job ? <EmptyState text="Create shares on the Owner tab first." /> : <>
      <div className="analysis-grid">
        <div className="panel chart-panel">
          <div className="panel-header"><div><strong>Entropy of each share</strong><span>8 is the highest possible</span></div></div>
          <ResponsiveContainer width="100%" height={260}><BarChart data={data}><CartesianGrid strokeDasharray="3 3" stroke="#dce4e5" /><XAxis dataKey="name" tick={{ fontSize: 14 }} /><YAxis domain={[0, 8]} tick={{ fontSize: 14 }} width={36} /><Tooltip /><Bar dataKey="entropy" fill="#2e75b6" barSize={64} isAnimationActive={false} /></BarChart></ResponsiveContainer>
        </div>
        <div className="panel metrics-panel">
          <div className="panel-header"><div><strong>Exact values</strong><span>Rounded to four places</span></div></div>
          <div className="table-wrap"><table><thead><tr><th>Share</th><th>Entropy</th></tr></thead><tbody>{job.metrics.map((row) => <tr key={row.share}><td>Share {row.share}</td><td>{row.entropy}</td></tr>)}</tbody></table></div>
        </div>
      </div>

      {showAdvancedAnalysis && <>
      <div className="panel leakage-panel">
        <div className="panel-header"><div><strong>Threshold leakage: what r−1 shares really say</strong><span>Paper Section IV-C2 argues that holding one share short of the threshold reveals nothing. This enumerates every GF(2⁸) coefficient tuple consistent with the shares an attacker holds.</span></div></div>
        <div className="leakage-controls">
          <div className="subset-picker">{job.shares.map((share) => <button key={share.index} className={heldPair.includes(share.index) ? "subset-chip selected" : "subset-chip withheld"} onClick={() => toggleHeld(share.index)} disabled={busy}><strong>{share.label}</strong><span>{heldPair.includes(share.index) ? "Held by attacker" : "Not obtained"}</span></button>)}</div>
          <button className="secondary-button" disabled={busy || heldPair.length !== heldCount} onClick={runLeakage}>Enumerate candidates</button>
        </div>
        {!leakage ? <EmptyState text={`Select the ${heldCount} shares the attacker holds, then enumerate.`} /> : <>
          <div className="leakage-stats">
            <div><span>Pixel pairs sampled</span><strong>{leakage.pairsExamined.toLocaleString()}</strong></div>
            <div><span>Candidate tuples per pair</span><strong>{leakage.candidatesPerPair}</strong></div>
            <div><span>Distinct secrets per pair</span><strong>{leakage.distinctSecretsPerPair}</strong></div>
            <div><span>Secret entropy</span><strong>{leakage.entropyBits.toFixed(3)} bits</strong></div>
            <div><span>Best guesser odds</span><strong>1 in {worstCase}</strong></div>
            <div><span>Candidates once share {threshold.r} appears</span><strong>{leakage.candidatesAfterExtraShare}</strong></div>
          </div>
          <div className="chart-panel">
            <ResponsiveContainer width="100%" height={240}><BarChart data={histogram}><CartesianGrid strokeDasharray="3 3" stroke="#dce4e5" /><XAxis dataKey="byte" interval={31} /><YAxis domain={[0, 0.45]} tickFormatter={(value: number) => `${value}%`} width={44} /><Tooltip formatter={(value) => [`${Number(value).toFixed(4)}%`, "likelihood"]} /><Bar dataKey="likelihood" fill="#2a78d6" /></BarChart></ResponsiveContainer>
          </div>
          <div className="leakage-verdict"><strong>{leakage.verdict}</strong><span>Choosing the candidate mean costs a mean absolute error of {leakage.guessMae.toFixed(2)} gray levels, identical to the {leakage.flatGrayMae.toFixed(2)} obtained by ignoring the shares and painting flat gray. {heldCount} share{heldCount === 1 ? "" : "s"} give the attacker nothing to aim at.</span></div>
          <div className="interaction-note"><i /> Sampled from {job.shares.length} generated shares using the true LR evaluation keys; every candidate reproduces all {heldCount} held shares exactly, so this is the attacker's real posterior, not a model of it.</div>
        </>}
      </div>

      <div className="panel leakage-panel">
        <div className="panel-header"><div><strong>Runtime and complexity</strong><span>Section IV-D of the paper states encryption O(n) and decryption O(n log₂ n). These are wall-clock measurements of this implementation.</span></div><button className="secondary-button" disabled={busy} onClick={runRuntime}>{busy ? "Measuring…" : "Measure runtime"}</button></div>
        {!runtime ? <EmptyState text="Press Measure runtime to time the owner phases, the three recovery stages, and the size sweep." /> : <>
          <div className="leakage-stats">
            <div><span>Owner encode</span><strong>{runtime.current.encodeMs.toFixed(1)} ms</strong></div>
            <div><span>Receiver, all three stages</span><strong>{runtime.current.receiverTotalMs.toFixed(1)} ms</strong></div>
            <div><span>Encryption slope vs pixels</span><strong>n^{runtime.scaling.encodeExponent.toFixed(2)}</strong></div>
            <div><span>Decryption slope vs pixels</span><strong>n^{runtime.scaling.recoverExponent.toFixed(2)}</strong></div>
            <div><span>Paper bound as a slope</span><strong>n^{runtime.scaling.modelExponents["O(n log2 n)"].toFixed(2)}</strong></div>
            <div><span>Repeats per timing</span><strong>{runtime.current.runs}</strong></div>
          </div>
          <div className="runtime-split">
            <div className="chart-panel">
              <ResponsiveContainer width="100%" height={220}><BarChart data={phases}><CartesianGrid strokeDasharray="3 3" stroke="#dce4e5" /><XAxis dataKey="name" interval={0} tick={{ fontSize: 9 }} /><YAxis /><Tooltip formatter={(value) => [`${Number(value).toFixed(2)} ms`, ""]} /><Bar dataKey="ms" fill="#1f4e79" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer>
            </div>
            <div className="table-wrap"><table><thead><tr><th>Image</th><th>Pixels</th><th>Encode</th><th>Stage 3</th><th>ms / kpx</th></tr></thead><tbody>{scaling.map((row) => <tr key={row.size}><td>{row.size}×{row.size}</td><td>{row.pixels.toLocaleString()}</td><td>{row.encode_ms.toFixed(1)} ms</td><td>{row.stage3_ms.toFixed(1)} ms</td><td>{row.stage3MsPerKpx.toFixed(3)}</td></tr>)}</tbody></table></div>
          </div>
          <div className="leakage-verdict"><strong>{runtime.verdict}</strong><span>Here n means the pixel count, the paper's input size, not the share count of the ({threshold.r}, {threshold.n}) scheme. A flat per-pixel cost under a model is the signature of that model holding; the fitted exponent is the same measurement in a different form.</span></div>
          <div className="interaction-note"><i /> The sweep re-runs the real pipeline on a synthetic ramp at 128, 256 and 512 pixels; the phase bars are timed on your uploaded image. Absolute times depend on this machine, the exponents do not.</div>
        </>}
      </div>

      <div className="panel leakage-panel">
        <div className="panel-header"><div><strong>Capacity against the Eq. 15 ceiling</strong><span>Equation 15 allows seven bits per share pixel, and every pixel the MSA peels off is paid from the same purse. This re-encodes your image at increasing protected areas.</span></div><button className="secondary-button" disabled={busy} onClick={runCapacity}>{busy ? "Measuring…" : "Measure envelope"}</button></div>
        {!capacityCurve ? <EmptyState text="Press Measure envelope to sweep the MSA area on this image. Eleven encodes, roughly six seconds." /> : <>
          <div className="leakage-stats">
            <div><span>Ceiling (Eq. 15)</span><strong>{capacityCurve.ceilingBpp.toFixed(1)} bpp</strong></div>
            <div><span>Peak measured rate</span><strong>{peakRate.toFixed(3)} bpp</strong></div>
            <div><span>Your MSA leaves</span><strong>{Number(job.stats.bpp_free).toFixed(3)} bpp</strong></div>
            <div><span>Above the {capacityCurve.claimBpp} bpp claim until</span><strong>{aboveClaim.toFixed(1)}% protected</strong></div>
            <div><span>Exact recoveries</span><strong>{exactPoints} / {envelope.length}</strong></div>
            <div><span>Protected areas swept</span><strong>{envelope.length}</strong></div>
          </div>
          <div className="chart-panel">
            <ResponsiveContainer width="100%" height={260}>
              <ComposedChart data={envelope} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#dce4e5" />
                <XAxis dataKey="protectedPercent" type="number" domain={[0, 100]} tickFormatter={(value: number) => `${value}%`} tick={{ fontSize: 10 }} label={{ value: "image area protected by the MSA", position: "insideBottom", offset: -2, fontSize: 10 }} />
                <YAxis domain={[0, capacityCurve.ceilingBpp + 0.4]} tick={{ fontSize: 10 }} width={44} label={{ value: "bits per pixel", angle: -90, position: "insideLeft", fontSize: 10 }} />
                <Tooltip formatter={(value) => [`${Number(value).toFixed(3)} bpp`, ""]} />
                <Area type="monotone" dataKey="msaCostBpp" stackId="cost" stroke="#1f4e79" fill="#1f4e79" fillOpacity={0.85} name="MSA stream" />
                <Area type="monotone" dataKey="codeCostBpp" stackId="cost" stroke="#7fb2e5" fill="#7fb2e5" fillOpacity={0.9} name="residual stream" />
                <Area type="monotone" dataKey="bppFree" stackId="cost" stroke="#0ca30c" fill="#0ca30c" fillOpacity={0.75} name="free room" />
                <ReferenceLine y={capacityCurve.ceilingBpp} stroke="#d03b3b" strokeDasharray="5 3" label={{ value: "Eq. 15 ceiling", fontSize: 9, fill: "#d03b3b", position: "right" }} />
                <ReferenceLine y={capacityCurve.claimBpp} stroke="#0ca30c" strokeDasharray="2 3" label={{ value: "paper's 5 bpp claim", fontSize: 9, fill: "#0b6b0b", position: "right" }} />
                {capacityCurve.operatingPoint !== null && <ReferenceLine x={capacityCurve.operatingPoint} stroke="#12283d" strokeDasharray="4 2" label={{ value: "your MSA", fontSize: 9, position: "top" }} />}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div className="leakage-verdict"><strong>{capacityCurve.verdict}</strong><span>The three bands are the whole budget: what the MSA costs, what the residual costs, and what is left for a payload. Their sum never reaches {capacityCurve.ceilingBpp} bpp because the header and tag take their share first.</span></div>
          <div className="interaction-note"><i /> Each point is a separate owner encoding of this image with the same seed, predictor and inpainting backend, followed by a Stage 3 recovery check. An MSA so large that the core header no longer fits would be refused and show as a gap; none of these areas were refused, so protecting more trades payload room rather than breaking the encoding.</div>
        </>}
      </div>

      <div className="panel leakage-panel">
        <div className="panel-header"><div><strong>Robustness beyond one bad share</strong><span>The baseline tests damage one share and always have three left. This corrupts every subset of this job's shares, so the point where recovery genuinely stops is measured rather than assumed.</span></div><button className="secondary-button" disabled={busy} onClick={runRobustness}>{busy ? "Sweeping…" : "Sweep damage"}</button></div>
        {!robustness ? <EmptyState text="Press Sweep damage to corrupt every subset of up to n-1 shares and re-verify them. Fifteen subsets on a 3-of-4 scheme." /> : <>
          <div className="leakage-stats">
            <div><span>Recovery stops at</span><strong>{stopsAt === null ? "never" : `${stopsAt} damaged`}</strong></div>
            <div><span>Tampers in the tagged bytes</span><strong>{inScopeTotal - missedTotal} / {inScopeTotal} caught</strong></div>
            <div><span>Edits outside the tag</span><strong>{outOfScopeTotal}</strong></div>
            <div><span>Clean shares wrongly rejected</span><strong>{cleanRejectedTotal}</strong></div>
            <div><span>Blind tag guesses</span><strong>{robustness.tag.guessAccepts} / {robustness.tag.guessTrials.toLocaleString()}</strong></div>
            <div><span>Collision search</span><strong>~{robustness.tag.birthdayAttempts.toLocaleString()} tries</strong></div>
          </div>
          <div className="chart-panel">
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={damage} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#dce4e5" />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} width={40} label={{ value: "share subsets", angle: -90, position: "insideLeft", fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="exact" stackId="outcome" fill="#2f8f5b" name="recovered exactly" />
                <Bar dataKey="refused" stackId="outcome" fill="#c9c2b7" name="fewer than r valid" />
                <Bar dataKey="missed" stackId="outcome" fill="#d03b3b" name="tamper missed" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="leakage-verdict"><strong>{robustness.verdict}</strong><span>The tag is keyed over the header, the LR preview and both streams - the bytes the receiver actually reads - so an edit that lands outside them changes nothing the recovery depends on. That is a property of what is tagged, not a hole in the digest.</span></div>
          <div className="interaction-note"><i /> One encoding per sweep; every subset is damaged the same deterministic way, re-verified, and recovered when enough shares survive. The blind-guess trial re-stamps a tampered share with random {robustness.tag.bits}-bit tags.</div>
        </>}
      </div>
      </>}
    </>}
  </section>;
}

function BatchTables({ batch, predictor, setPredictor, runBatch, busy }: { batch: BatchReport | null; predictor: Predictor; setPredictor: (value: Predictor) => void; runBatch: () => void; busy: boolean }) {
  const rows = batch?.rows ?? [];
  const summary = batch?.summary;
  const chart = rows.map((row) => ({ image: row.image, ours: row.bppPaper, quoted: row.quotedBpp ?? 0 }));
  const delta = (value: number | null) => value === null ? "—" : `${value > 0 ? "+" : ""}${value.toFixed(4)}`;
  return <section>
    <div className="page-heading"><div><h2>The paper's per-image tables, rebuilt</h2><p>Tables I to III report one column per test image. This runs every bundled substitute through one full owner-to-receiver pass and lines the measured columns up beside the published ones.</p></div></div>
    <div className="panel leakage-panel">
      <div className="panel-header"><div><strong>Corpus run</strong><span>Encode, three recovery stages, share statistics, fidelity, and one damaged share - for each image separately.</span></div></div>
      <div className="attack-controls">
        <select value={predictor} onChange={(event) => setPredictor(event.target.value as Predictor)} aria-label="Batch predictor">{Object.entries(predictorLabels).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select>
        <button className="primary-button" disabled={busy} onClick={runBatch}>{busy ? "Running the corpus…" : batch ? "Run again" : "Run all eight images"}</button>
      </div>
      {!batch || !summary ? <div className="explain-callout"><strong>Nothing measured yet</strong><span>The run takes about fifteen seconds: eight encodes, thirty-two recoveries and the statistics of thirty-two shares. It uses the bundled images, so it works before you upload anything.</span></div> : <>
        <div className="leakage-stats">
          <div><span>Images</span><strong>{summary.images}</strong></div>
          <div><span>Exact Stage 3</span><strong>{summary.stage3Exact} / {summary.images}</strong></div>
          <div><span>Exact after a damaged share</span><strong>{summary.resilientRecoveries} / {summary.images}</strong></div>
          <div><span>Mean measured rate</span><strong>{summary.meanBppPaper.toFixed(4)} bpp</strong></div>
          <div><span>Paper's quoted average</span><strong>{summary.meanQuotedBpp === null ? "—" : `${summary.meanQuotedBpp.toFixed(4)} bpp`}</strong></div>
          <div><span>Mean absolute gap</span><strong>{summary.meanAbsBppDelta === null ? "—" : `${summary.meanAbsBppDelta.toFixed(4)} bpp`}</strong></div>
          <div><span>Above the {batch.claimBpp} bpp claim</span><strong>{summary.imagesAboveClaim} / {summary.images}</strong></div>
          <div><span>Mean NPCR</span><strong>{summary.meanNpcr.toFixed(4)} %</strong></div>
          <div><span>Mean UACI</span><strong>{summary.meanUaci.toFixed(4)} %</strong></div>
        </div>
        <div className="chart-panel">
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={chart} margin={{ top: 8, right: 16, bottom: 4, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#dce4e5" />
              <XAxis dataKey="image" tick={{ fontSize: 10 }} />
              <YAxis domain={[0, batch.ceilingBpp]} tick={{ fontSize: 10 }} width={44} label={{ value: "bits per pixel", angle: -90, position: "insideLeft", fontSize: 10 }} />
              <Tooltip formatter={(value) => [`${Number(value).toFixed(4)} bpp`, ""]} />
              <Bar dataKey="ours" fill="#1f4e79" name="this implementation" />
              <Bar dataKey="quoted" fill="#c9c2b7" name="paper, Table III" />
              <ReferenceLine y={batch.claimBpp} stroke="#0ca30c" strokeDasharray="2 3" label={{ value: "paper's 5 bpp claim", fontSize: 9, fill: "#0b6b0b", position: "right" }} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="table-wrap"><table>
          <thead><tr><th>Image</th><th>Region the annotation hides</th><th>This run</th><th>Paper</th><th>Δ bpp</th><th>≥ {batch.claimBpp} bpp</th><th>Stages 1 / 2 / 3 exact</th><th>One share damaged</th></tr></thead>
          <tbody>{rows.map((row) => <tr key={row.image}>
            <td>{row.image}</td>
            <td>{row.msaNote || `${row.msaHeight}×${row.msaWidth} at ${row.msaTop},${row.msaLeft}`}<small> {row.msaPercent.toFixed(3)} % of the image</small></td>
            <td>{row.bppPaper.toFixed(4)} bpp</td>
            <td>{row.quotedBpp === null ? "—" : `${row.quotedBpp.toFixed(4)} bpp`}</td>
            <td>{delta(row.bppDelta)}</td>
            <td>{row.abovePaperClaim ? "yes" : "no"}</td>
            <td>{row.stage1Exact ? "yes" : "no"} / {row.stage2Exact ? "yes" : "no"} / {row.stage3Exact ? "yes" : "no"}</td>
            <td>{row.tamperedShareDetected ? "detected" : "missed"} · {row.tamperedRecoveryExact ? "exact" : "wrong"}</td>
          </tr>)}</tbody>
        </table></div>
        <div className="table-wrap"><table>
          <thead><tr><th>Image</th><th>Share entropy</th><th>H corr.</th><th>V corr.</th><th>NPCR</th><th>UACI</th><th>Masked PSNR</th><th>Masked SSIM</th><th>Encode</th></tr></thead>
          <tbody>{rows.map((row) => <tr key={row.image}>
            <td>{row.image}</td>
            <td>{row.shareEntropy.toFixed(4)}</td>
            <td>{row.horizontalCorrelation.toFixed(4)}</td>
            <td>{row.verticalCorrelation.toFixed(4)}</td>
            <td>{row.npcr.toFixed(4)} %</td>
            <td>{row.uaci.toFixed(4)} %</td>
            <td>{row.maskedPsnr === null ? "∞" : `${row.maskedPsnr.toFixed(2)} dB`}</td>
            <td>{row.maskedSsim.toFixed(4)}</td>
            <td>{row.encodeMs.toFixed(0)} ms</td>
          </tr>)}</tbody>
        </table></div>
        <div className="panel-header"><div><strong>Where this sits among the published schemes</strong><span>Table III's averages are quoted from the paper and none of those schemes is reimplemented. Only the last bar is measured here.</span></div></div>
        <div className="chart-panel">
          <ResponsiveContainer width="100%" height={310}>
            <BarChart data={batch.comparison.rates} layout="vertical" margin={{ top: 8, right: 24, bottom: 4, left: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#dce4e5" horizontal={false} />
              <XAxis type="number" domain={[0, batch.ceilingBpp]} tick={{ fontSize: 10 }} />
              <YAxis type="category" dataKey="scheme" width={158} tick={{ fontSize: 9 }} />
              <Tooltip formatter={(value) => [`${Number(value).toFixed(4)} bpp`, "average rate"]} />
              <Bar dataKey="bpp">{batch.comparison.rates.map((rate) => <Cell key={rate.scheme} fill={rate.ours ? "#1f4e79" : "#c9c2b7"} />)}</Bar>
              <ReferenceLine x={batch.claimBpp} stroke="#0ca30c" strokeDasharray="2 3" label={{ value: "the paper's 5 bpp claim", fontSize: 9, fill: "#0b6b0b", position: "right" }} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <div className="table-wrap"><table>
          <thead><tr><th>Property Table IV compares</th><th>What the paper reports</th><th>This implementation</th><th>Measured on the corpus above</th><th>Evidence</th></tr></thead>
          <tbody>{batch.comparison.features.map((feature) => <tr key={feature.property}>
            <td>{feature.property}</td>
            <td>{feature.published}</td>
            <td>{feature.ours}</td>
            <td>{feature.measured}</td>
            <td>{feature.evidence}</td>
          </tr>)}</tbody>
        </table></div>
        <div className="leakage-verdict"><strong>{batch.comparison.verdict}</strong></div>
        <div className="leakage-verdict"><strong>{batch.verdict}</strong><span>Entropy, correlation, NPCR and UACI are averaged over every share this run produced, measured against the ideal values of the paper's Eqs. 20 and 21. The rate column uses the paper's own formula, so the gap is the images and the MSA placement, not the arithmetic.</span></div>
        <div className="interaction-note"><i /> The hidden region for each image is the author annotation from <code>data/reference_msa.json</code>, the same 60×40 window E12 scores the automatic selectors against. These are public substitute pictures, so a per-image gap against the published table is expected; what is being checked is whether an independent implementation reproduces the same order of magnitude on every image at once.</div>
      </>}
    </div>
  </section>;
}

function ByteGrid({ label, grid, against, note }: { label: string; grid: number[][]; against: number[][] | null; note: string }) {
  return <div className="byte-grid"><strong>{label}</strong><div>{grid.map((row, r) => <div key={r}>{row.map((value, c) => <span key={c} className={against && against[r][c] !== value ? "byte changed" : "byte"}>{value}</span>)}</div>)}</div><small>{note}</small></div>;
}

function WorkedExamplesPanel({ worked, run, busy }: { worked: WorkedExamples | null; run: () => void; busy: boolean }) {
  const five = worked?.figure5;
  const six = worked?.figure6;
  const summary = worked?.summary;
  const bytes = (values: number[], changed: number[] | null) => values.map((value, index) => <span key={index} className={changed && changed[index] !== value ? "byte changed" : "byte"}>{value}</span>);
  return <section>
    <div className="page-heading"><div><p className="eyebrow">06 / WORKED EXAMPLES</p><h2>The paper's own figures, digit by digit</h2><p>Figures 5 and 6 are the only places the paper prints real numbers. Every one of them is re-derived here through this project's GF(2⁸) sharing, residual extraction, Huffman coder and 2×4 expansion.</p></div></div>
    <div className="panel leakage-panel">
      <div className="panel-header"><div><strong>Re-run both figures</strong><span>The inputs are constants transcribed from the paper, so this costs milliseconds and needs no uploaded image or owner job.</span></div><button className="primary-button" disabled={busy} onClick={run}>{busy ? "Re-running the figures…" : worked ? "Run again" : "Re-run Figures 5 and 6"}</button></div>
      {!worked || !five || !six || !summary ? <div className="explain-callout"><strong>Nothing run yet</strong><span>Press the button and both figures come out of the same code paths that protect an uploaded image - the same field polynomial, the same residual extraction, the same expansion - so a disagreement is a statement about the paper rather than about a special-case demo.</span></div> : <>
        <div className="leakage-stats">
          <div><span>Printed quantities checked</span><strong>{summary.checks}</strong></div>
          <div><span>Reproduce unchanged</span><strong>{summary.exact} / {summary.checks}</strong></div>
          <div><span>Differ by convention</span><strong>{summary.conventions}</strong></div>
          <div><span>Disagree with the figure</span><strong>{summary.paperSlips}</strong></div>
          <div><span>Field polynomial</span><strong>{summary.fieldPolynomial}</strong></div>
          <div><span>Figure 6 share slots filled</span><strong>{six.usedSlots} / {six.capacitySlots}</strong></div>
        </div>
        <div className="panel-header"><div><strong>Figure 5 · a (3, 4) scheme over GF(2⁸)</strong><span>Two blocks, each one secret pair under a degree-2 polynomial. The equations printed beside the figure give these shares; <code>share_pairs</code> evaluates the same polynomial at the same keys.</span></div></div>
        <div className="table-wrap"><table>
          <thead><tr><th>Block</th><th>Secret pair</th><th>a₂</th><th>Key x</th><th>The figure's equations give</th><th>This implementation</th><th>Any 3 of 4 recover</th></tr></thead>
          <tbody>{five.blocks.map((block) => <tr key={block.block}>
            <td>{block.block}</td>
            <td>{bytes(block.pair, null)}</td>
            <td>{bytes([block.coefficient], null)}</td>
            <td>{bytes([block.key], null)}</td>
            <td>{bytes(block.equationShares, null)}</td>
            <td>{bytes(block.computedShares, block.equationShares)}</td>
            <td>{block.subsetsRecovered}</td>
          </tr>)}</tbody>
        </table></div>
        <div className="table-wrap"><table>
          <thead><tr><th>Same values stacked as Figure 5's four-share column</th><th>Share 1</th><th>Share 2</th><th>Share 3</th><th>Share 4</th></tr></thead>
          <tbody>
            <tr><td>As printed in the figure</td>{five.printedStackColumn.map((pair, index) => <td key={index}>{bytes(pair, five.computedStackColumn[index])}</td>)}</tr>
            <tr><td>From the equations above</td>{five.computedStackColumn.map((pair, index) => <td key={index}>{bytes(pair, null)}</td>)}</tr>
          </tbody>
        </table></div>
        <div className="panel-header"><div><strong>Figure 6 · the 2×4 expansion of one 4×4 block</strong><span>Highlighted cells are where a step changed a value, or where the printed grid disagrees with what this code writes.</span></div></div>
        <div className="byte-grids">
          <ByteGrid label="Masked M" grid={six.masked} against={null} note="the block the owner starts from" />
          <ByteGrid label="Predicted H" grid={six.predicted} against={null} note="the prediction this project reads the residuals off" />
          <ByteGrid label="Encrypted share" grid={six.encryptedShare} against={null} note="share values at block position 0, the figure's fill elsewhere" />
          <ByteGrid label="With the code share" grid={six.finalShare} against={six.encryptedShare} note="3 code bytes written to redundant slots 0 to 2" />
          <ByteGrid label="With additional data" grid={six.embeddedShare} against={six.finalShare} note="11 more bytes of someone else's message - Eq. 15 allows exactly 14" />
        </div>
        <div className="table-wrap"><table>
          <thead><tr><th>Residual sequence E = M − H</th><th>Values</th><th>Where the order comes from</th></tr></thead>
          <tbody>
            <tr><td>Printed under Figure 6</td><td>{bytes(six.printedSequence, null)}</td><td>row-major over the 4×4, skipping the block-first cell of each 2×2</td></tr>
            <tr><td>This code, same order</td><td>{bytes(six.computedSequence, six.printedSequence)}</td><td>{summary.figure6SequenceMatches ? "identical to the printed line" : "differs from the printed line"}</td></tr>
            <tr><td>What this project feeds the coder</td><td>{bytes(six.blockMajorSequence, six.printedSequence)}</td><td>the same twelve symbols, block-major; {six.ourStreamBits} bits of self-describing Huffman stream for the real image</td></tr>
          </tbody>
        </table></div>
        <div className="table-wrap"><table>
          <thead><tr><th>How the compression code is read</th><th>Bits</th><th>Packed bytes</th><th>The printed 162 49 79 165 22 0</th></tr></thead>
          <tbody>
            <tr><td>The indicator line Figure 6 prints</td><td>{six.bitLength}</td><td>{bytes(six.computedBytes, six.printedBytes)}</td><td>{summary.figure6ByteStringMatches ? "reproduced" : "only the first byte agrees"}</td></tr>
            <tr><td>The same line with the third indicator as 0011</td><td>{six.bitLength - 1}</td><td>{bytes(six.variantBytes, six.printedBytes)}</td><td>{summary.figure6VariantMatches ? "all six bytes reproduced" : "does not reproduce"}</td></tr>
          </tbody>
        </table></div>
        <div className="panel-header"><div><strong>Every printed quantity in both figures</strong><span>One row per number. "Convention" is the same information in a different order; "paper slip" is a value this code disagrees with, alongside the arithmetic inside the figure that explains the disagreement.</span></div></div>
        <div className="table-wrap"><table>
          <thead><tr><th>Figure</th><th>Quantity</th><th>The paper prints</th><th>This implementation</th><th>Verdict</th><th>Why</th></tr></thead>
          <tbody>{worked.checks.map((check, index) => <tr key={index}>
            <td>{check.example}</td>
            <td>{check.quantity}</td>
            <td className="byte-list">{check.paperPrints}</td>
            <td className="byte-list">{check.thisImplementation}</td>
            <td><span className={check.kind === "exact" ? "kind-badge" : check.kind === "paper slip" ? "kind-badge slip" : "kind-badge convention"}>{check.kind}</span></td>
            <td>{check.note}</td>
          </tr>)}</tbody>
        </table></div>
        <div className="leakage-verdict"><strong>{worked.verdict}</strong><span>Masked block rebuilds exactly from the share plus the low-resolution pair: {six.maskedRebuiltExact ? "yes" : "no"}. Nothing here is a transcription - the figure is fed through <code>pss/worked_examples.py</code>, which calls the same <code>share_pairs</code>, <code>recover_pairs</code>, <code>residual_sequence</code> and <code>expand_share</code> that your uploaded image uses, and the run is stored as experiment E22.</span></div>
      </>}
    </div>
  </section>;
}

function describeAttack(attack: AttackResult, { r }: Threshold): { good: boolean; title: string; text: string } {
  const left = attack.validIndexes.length;
  const tooFew = `Only ${left} good shares are left and ${r} are needed, so nothing is recovered.`;
  if (attack.attack === "one_pixel" || attack.attack === "modified_block") {
    const what = attack.attack === "one_pixel" ? "One pixel of Share 2 was changed" : "A block of pixels in Share 2 was changed";
    if (attack.detected) return { good: true, title: "Change found", text: attack.exact ? `${what}. That share was rejected, and the image still came back exactly.` : `${what}, so that share was rejected. ${tooFew}` };
  }
  if (attack.attack === "one_missing" && attack.exact) return { good: true, title: "Image still recovered", text: `One share is missing, but any ${r} shares are enough. The image came back exactly.` };
  if ((attack.attack === "one_missing" || attack.attack === "two_missing") && attack.recovery === "rejected") return { good: true, title: "Recovery refused", text: tooFew };
  if (attack.attack === "wrong_master_key" && attack.detected) return { good: true, title: "Wrong key refused", text: "No share passes its check with the wrong key, so nothing is recovered." };
  if (attack.attack === "wrong_data_hider_key" && attack.detected) return { good: true, title: "Wrong key refused", text: "The hidden note cannot be read with the wrong key." };
  if (attack.attack === "corrupted_data_hider_payload" && attack.detected) return { good: true, title: "Damage found", text: "The hidden note failed its check, so it is not shown." };
  return { good: false, title: attack.detected ? "Change found" : "Change not found", text: attack.message };
}

function Summary({ job, attack, attackType, setAttackType, runAttack, busy }: { job: Job | null; attack: AttackResult | null; attackType: string; setAttackType: (value: string) => void; runAttack: () => void; busy: boolean }) {
  const t: Threshold = job?.threshold ?? { r: 3, n: 4 };
  const outcome = attack ? describeAttack(attack, t) : null;
  const list = (indexes: number[]) => indexes.length ? indexes.map((index) => index + 1).join(", ") : "None";
  const rows = [
    ["Shares needed for the full image", `All ${t.n}`, `Any ${t.r}`],
    ["Changed share", "Not checked", "Caught and rejected"],
    ["Filling the hole", "GICA neural network", "GICA, LaMa or a simple fill"],
    ["Enlarging the preview", "RCAN neural network", "Two-pass: RCAN and a second network"],
  ];
  return <section>
    <div className="page-heading"><div><h2>Attack test and comparison</h2><p>Try an attack, then compare with the base paper.</p></div></div>
    {!job ? <EmptyState text="Create shares on the Owner tab first." /> : <div className="summary-grid">
      <div className="panel summary-panel attack-panel"><div className="panel-header"><div><strong>Live attack test</strong></div></div><div className="attack-controls"><select value={attackType} onChange={(event) => setAttackType(event.target.value)}><option value="one_pixel">Change one pixel</option><option value="modified_block">Change a block</option><option value="one_missing">Remove one share</option><option value="two_missing">Remove two shares</option><option value="wrong_master_key">Wrong master key</option><option value="wrong_data_hider_key">Wrong note key</option><option value="corrupted_data_hider_payload">Damage the hidden note</option></select><button className="secondary-button" disabled={busy} onClick={runAttack}>Run attack</button></div>{outcome && attack && <div className={outcome.good ? "attack-result detected" : "attack-result"}><strong>{outcome.title}</strong><span>{outcome.text}</span>{attack.domain === "recovery" && <dl><div><dt>Good shares</dt><dd>{list(attack.validIndexes)}</dd></div><div><dt>Shares used</dt><dd>{list(attack.usedIndexes)}</dd></div><div><dt>Recovery</dt><dd>{attack.exact ? "Exact" : "Refused"}</dd></div></dl>}</div>}</div>
      <div className="panel summary-panel paper-panel"><div className="panel-header"><div><strong>Paper and my version</strong></div></div><div className="table-wrap"><table><thead><tr><th>Point</th><th>Paper</th><th>My version</th></tr></thead><tbody>{rows.map(([point, paper, mine]) => <tr key={point}><td>{point}</td><td>{paper}</td><td>{mine}</td></tr>)}</tbody></table></div></div>
    </div>}
  </section>;
}

function EmptyState({ text }: { text: string }) { return <div className="empty-state"><strong>{text}</strong></div> }

export default App;
