const STATUSES = ["open", "in_progress", "resolved"];
const CATEGORIES = ["billing", "bug", "feature_request", "account", "other"];
const PRIORITIES = ["low", "medium", "high", "urgent"];

let activeStatusFilter = "";

const form = document.getElementById("ticket-form");
const ticketsList = document.getElementById("tickets-list");
const ticketCount = document.getElementById("ticket-count");
const alertBox = document.getElementById("alert-box");

function showAlert(message, type = "success") {
  alertBox.textContent = message;
  alertBox.className = `alert ${type}`;
  clearTimeout(showAlert._timer);
  showAlert._timer = setTimeout(() => {
    alertBox.className = "alert hidden";
  }, 3500);
}

async function apiRequest(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

function buildSelect(options, selectedValue, placeholderLabel) {
  const select = document.createElement("select");
  if (placeholderLabel !== undefined) {
    const emptyOpt = document.createElement("option");
    emptyOpt.value = "";
    emptyOpt.textContent = placeholderLabel;
    if (!selectedValue) emptyOpt.selected = true;
    select.appendChild(emptyOpt);
  }
  for (const opt of options) {
    const option = document.createElement("option");
    option.value = opt;
    option.textContent = opt.replace("_", " ");
    if (selectedValue === opt) option.selected = true;
    select.appendChild(option);
  }
  return select;
}

function renderTickets(tickets) {
  ticketCount.textContent = `${tickets.length} ticket${tickets.length === 1 ? "" : "s"}`;
  ticketsList.innerHTML = "";

  if (tickets.length === 0) {
    const empty = document.createElement("div");
    empty.className = "empty-state";
    empty.textContent = "No tickets yet. Create one above to get started.";
    ticketsList.appendChild(empty);
    return;
  }

  for (const ticket of tickets) {
    const card = document.createElement("article");
    card.className = "ticket-card";

    const top = document.createElement("div");
    top.className = "ticket-top";

    const titleWrap = document.createElement("div");
    const title = document.createElement("h3");
    title.className = "ticket-title";
    const idSpan = document.createElement("span");
    idSpan.className = "ticket-id";
    idSpan.textContent = `#${ticket.id}`;
    title.appendChild(idSpan);
    title.appendChild(document.createTextNode(ticket.subject));
    titleWrap.appendChild(title);

    const badgeRow = document.createElement("div");
    if (ticket.needsHumanReview) {
      const b = document.createElement("span");
      b.className = "badge badge-warn";
      b.textContent = "Needs Review";
      badgeRow.appendChild(b);
    }
    if (ticket.humanOverridden) {
      const b = document.createElement("span");
      b.className = "badge badge-info";
      b.textContent = "Human Edited";
      badgeRow.appendChild(b);
    }
    if (badgeRow.children.length > 0) {
      titleWrap.appendChild(badgeRow);
    }

    const actions = document.createElement("div");
    actions.className = "ticket-actions";

    const retriageBtn = document.createElement("button");
    retriageBtn.className = "btn";
    retriageBtn.textContent = "Re-triage";
    retriageBtn.addEventListener("click", async () => {
      retriageBtn.disabled = true;
      retriageBtn.textContent = "Triaging...";
      try {
        const res = await apiRequest(`/api/tickets/${ticket.id}/triage`, { method: "POST" });
        const t = res.triage;
        if (t && t.success) {
          showAlert(`Re-triaged #${ticket.id} in ${t.latencyMs}ms (${t.attempts} attempt${t.attempts === 1 ? "" : "s"})`);
        } else {
          showAlert(`Triage fallback used for #${ticket.id}: ${t?.error || "model unavailable"}`, "error");
        }
        await loadTickets();
      } catch (err) {
        showAlert(err.message, "error");
        retriageBtn.disabled = false;
        retriageBtn.textContent = "Re-triage";
      }
    });

    const deleteBtn = document.createElement("button");
    deleteBtn.className = "btn btn-danger";
    deleteBtn.textContent = "Delete";
    deleteBtn.addEventListener("click", async () => {
      try {
        await apiRequest(`/api/tickets/${ticket.id}`, { method: "DELETE" });
        showAlert(`Deleted ticket #${ticket.id}`);
        await loadTickets();
      } catch (err) {
        showAlert(err.message, "error");
      }
    });

    actions.appendChild(retriageBtn);
    actions.appendChild(deleteBtn);

    top.appendChild(titleWrap);
    top.appendChild(actions);

    const body = document.createElement("p");
    body.className = "ticket-body";
    body.textContent = ticket.body;

    const controls = document.createElement("div");
    controls.className = "ticket-controls";

    const statusGroup = document.createElement("label");
    statusGroup.className = "control-group";
    statusGroup.textContent = "Status:";
    const statusSelect = buildSelect(STATUSES, ticket.status);
    statusSelect.addEventListener("change", () => patchTicket(ticket.id, { status: statusSelect.value }));
    statusGroup.appendChild(statusSelect);

    const categoryGroup = document.createElement("label");
    categoryGroup.className = "control-group";
    categoryGroup.textContent = "Category:";
    const categorySelect = buildSelect(CATEGORIES, ticket.category, "— untriaged —");
    categorySelect.addEventListener("change", () =>
      patchTicket(ticket.id, { category: categorySelect.value || null })
    );
    categoryGroup.appendChild(categorySelect);

    const priorityGroup = document.createElement("label");
    priorityGroup.className = "control-group";
    priorityGroup.textContent = "Priority:";
    const prioritySelect = buildSelect(PRIORITIES, ticket.priority, "— untriaged —");
    prioritySelect.addEventListener("change", () =>
      patchTicket(ticket.id, { priority: prioritySelect.value || null })
    );
    priorityGroup.appendChild(prioritySelect);

    controls.appendChild(statusGroup);
    controls.appendChild(categoryGroup);
    controls.appendChild(priorityGroup);

    card.appendChild(top);
    if (ticket.summary) {
      const summaryEl = document.createElement("p");
      summaryEl.className = "ticket-summary";
      summaryEl.textContent = `AI Summary: ${ticket.summary}`;
      card.appendChild(summaryEl);
    }
    card.appendChild(body);
    card.appendChild(controls);
    ticketsList.appendChild(card);
  }
}

async function patchTicket(id, updates) {
  try {
    await apiRequest(`/api/tickets/${id}`, {
      method: "PATCH",
      body: JSON.stringify(updates),
    });
    showAlert(`Updated ticket #${id}`);
    await loadTickets();
  } catch (err) {
    showAlert(err.message, "error");
  }
}

async function loadTickets() {
  const query = activeStatusFilter ? `?status=${encodeURIComponent(activeStatusFilter)}` : "";
  try {
    const data = await apiRequest(`/api/tickets${query}`);
    renderTickets(data.tickets);
  } catch (err) {
    showAlert(err.message, "error");
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const subject = form.subject.value.trim();
  const body = form.body.value.trim();
  if (!subject || !body) return;

  const submitBtn = document.getElementById("submit-btn");
  submitBtn.disabled = true;
  submitBtn.textContent = "Creating & Triaging...";

  try {
    const res = await apiRequest("/api/tickets", {
      method: "POST",
      body: JSON.stringify({ subject, body }),
    });
    form.reset();
    if (res.triage && !res.triage.success) {
      showAlert(`Ticket #${res.ticket.id} created with fallback triage (${res.triage.error})`, "error");
    } else if (res.triage) {
      showAlert(`Ticket #${res.ticket.id} created & triaged in ${res.triage.latencyMs}ms`);
    } else {
      showAlert("Ticket created");
    }
    await loadTickets();
  } catch (err) {
    showAlert(err.message, "error");
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Create Ticket";
  }
});

document.querySelectorAll(".filter-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeStatusFilter = btn.dataset.status || "";
    await loadTickets();
  });
});

loadTickets();
