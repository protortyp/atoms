document.addEventListener("DOMContentLoaded", () => {
  // Theorem ledger category + text search filter
  const buttons = Array.from(document.querySelectorAll(".filter-btn[data-cat]"));
  const searchEl = document.getElementById("ledger-search");
  const rows = Array.from(document.querySelectorAll("#theorem-ledger tbody tr"));
  const countEl = document.getElementById("ledger-count");
  let activeCat = "all";

  function applyFilters() {
    const q = searchEl ? searchEl.value.trim().toLowerCase() : "";
    let shown = 0;
    for (const row of rows) {
      const catOk = activeCat === "all" || row.dataset.cat === activeCat;
      const textOk = !q || row.textContent.toLowerCase().includes(q);
      const match = catOk && textOk;
      row.classList.toggle("hidden-row", !match);
      if (match) shown += 1;
    }
    for (const btn of buttons) {
      const isActive = btn.dataset.cat === activeCat;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-pressed", String(isActive));
    }
    if (countEl) {
      countEl.textContent = `Showing ${shown} / ${rows.length} theorems`;
    }
  }

  for (const btn of buttons) {
    btn.addEventListener("click", () => {
      activeCat = btn.dataset.cat || "all";
      applyFilters();
    });
  }
  if (searchEl) {
    searchEl.addEventListener("input", applyFilters);
  }
  applyFilters();

  function wireCopy(btnId, codeId, statusId, label) {
    const btn = document.getElementById(btnId);
    const codeEl = document.getElementById(codeId);
    const statusEl = document.getElementById(statusId);
    if (!btn || !codeEl) return;
    btn.addEventListener("click", async () => {
      const text = codeEl.textContent ? codeEl.textContent.trim() : "";
      try {
        await navigator.clipboard.writeText(text);
        if (statusEl) statusEl.textContent = `Copied ${label}.`;
      } catch {
        const range = document.createRange();
        range.selectNodeContents(codeEl);
        const sel = window.getSelection();
        if (sel) {
          sel.removeAllRanges();
          sel.addRange(range);
        }
        if (statusEl) statusEl.textContent = `Selected ${label} (Ctrl+C).`;
      }
    });
  }

  wireCopy("copy-quick-btn", "quick-code", "quick-copy-status", "example");
  wireCopy("copy-repro-btn", "repro-code", "repro-copy-status", "commands");
  wireCopy("copy-bibtex-btn", "bibtex-code", "copy-status", "BibTeX");
});