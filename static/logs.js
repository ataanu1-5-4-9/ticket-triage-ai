let activeSuccessFilter = "";
let selectedRunId = null;

const tbody = document.getElementById("runs-tbody");
const detailCard = document.getElementById("run-detail");

function renderStats(runs) {
  const total = runs.length;
  document.getElementById("stat-total").textContent = String(total);

  if (total === 0) {
    document.getElementById("stat-success").textContent = "—";
    document.getElementById("stat-latency").textContent = "—";
    document.getElementById("stat-retries").textContent = "0";
    return;
  }

  const okCount = runs.filter((r) => r.success).length;
  const avgMs = Math.round(runs.reduce((acc, r) => acc + r.latencyMs, 0) / total);
  const retriedCount = runs.filter((r) => r.attempts > 1).length;

  document.getElementById("stat-success").textContent = `${((okCount / total) * 100).toFixed(0)}%`;
  document.getElementById("stat-latency").textContent = `${avgMs} ms`;
  document.getElementById("stat-retries").textContent = String(retriedCount);
}

function showDetail(run) {
  selectedRunId = run.id;
  detailCard.classList.remove("hidden");
  document.getElementById("detail-title").textContent = `Run #${run.id} (${run.promptVersion} • ${run.model})`;

  const errWrap = document.getElementById("detail-error-wrap");
  if (run.error) {
    errWrap.classList.remove("hidden");
    document.getElementById("detail-error").textContent = run.error;
  } else {
    errWrap.classList.add("hidden");
  }

  document.getElementById("detail-system").textContent = run.systemPrompt || "(empty)";
  document.getElementById("detail-user").textContent = run.userPrompt || "(empty)";
  document.getElementById("detail-raw").textContent = run.rawResponse || "(no response)";
  document.getElementById("detail-parsed").textContent = run.parsedOutput
    ? JSON.stringify(run.parsedOutput, null, 2)
    : "(null - fallback used)";

  document.querySelectorAll("#runs-tbody tr").forEach((tr) => {
    tr.classList.toggle("selected", Number(tr.dataset.runId) === run.id);
  });
}

function renderRuns(runs) {
  renderStats(runs);
  tbody.innerHTML = "";

  if (runs.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 8;
    td.textContent = "No AI runs recorded yet. Create or re-triage a ticket to see traces.";
    tr.appendChild(td);
    tbody.appendChild(tr);
    detailCard.classList.add("hidden");
    return;
  }

  for (const run of runs) {
    const tr = document.createElement("tr");
    tr.dataset.runId = String(run.id);
    if (run.id === selectedRunId) tr.classList.add("selected");

    const cells = [
      `#${run.id}`,
      run.ticketId ? `#${run.ticketId} ${run.ticketSubject || ""}`.trim() : "(deleted ticket)",
      run.promptVersion,
      run.model,
      null, // outcome badge
      String(run.attempts),
      `${run.latencyMs} ms`,
      new Date(run.createdAt).toLocaleTimeString(),
    ];

    cells.forEach((val, idx) => {
      const td = document.createElement("td");
      if (idx === 4) {
        const badge = document.createElement("span");
        badge.className = `badge ${run.success ? "badge-success" : "badge-danger"}`;
        badge.textContent = run.success ? "Success" : "Fallback";
        td.appendChild(badge);
        if (run.humanOverridden) {
          const override = document.createElement("span");
          override.className = "badge badge-info";
          override.style.marginLeft = "6px";
          override.textContent = "Overridden";
          td.appendChild(override);
        }
      } else {
        td.textContent = val;
      }
      tr.appendChild(td);
    });

    tr.addEventListener("click", () => showDetail(run));
    tbody.appendChild(tr);
  }
}

async function loadRuns() {
  const query = activeSuccessFilter ? `?success=${encodeURIComponent(activeSuccessFilter)}` : "";
  const res = await fetch(`/api/ai-runs${query}`);
  const data = await res.json();
  renderRuns(data.runs || []);
}

document.querySelectorAll(".filter-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeSuccessFilter = btn.dataset.success || "";
    await loadRuns();
  });
});

document.getElementById("refresh-btn").addEventListener("click", loadRuns);

loadRuns();
