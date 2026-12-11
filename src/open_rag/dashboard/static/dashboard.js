/* OpenRAG Dashboard — client helpers for theme toggle, HTMX error swaps, upload dropzone, and SSE logs */

(function () {
  "use strict";

  var activeEventSource = null;
  var activeLogContainer = null;

  var SSE_EVENT_TYPES = [
    "run_started",
    "plan_ready",
    "doc_started",
    "stage_finished",
    "doc_finished",
    "doc_failed",
    "doc_deleted",
    "janitor_finished",
    "run_finished",
    "job_terminated",
  ];

  function preferredTheme() {
    var saved = localStorage.getItem("openrag-theme");
    if (saved === "light" || saved === "dark") {
      return saved;
    }
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      return "dark";
    }
    return "light";
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    var btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.textContent = theme === "dark" ? "Light theme" : "Dark theme";
    }
  }

  function initThemeToggle() {
    var current = localStorage.getItem("openrag-theme");
    if (current === "light" || current === "dark") {
      applyTheme(current);
    } else {
      applyTheme(preferredTheme());
    }
    var btn = document.getElementById("theme-toggle");
    if (btn && !btn.dataset.boundTheme) {
      btn.dataset.boundTheme = "1";
      btn.addEventListener("click", function () {
        var next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        localStorage.setItem("openrag-theme", next);
        applyTheme(next);
      });
    }
  }

  function closeLogStream() {
    if (activeEventSource) {
      activeEventSource.close();
      activeEventSource = null;
    }
    activeLogContainer = null;
  }

  function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function summarizeEvent(payload) {
    var t = payload.type || "event";
    if (t === "run_started") return "Ingestion run started";
    if (t === "plan_ready") {
      return (
        "Plan: +" + payload.added +
        " ~" + payload.modified +
        " moved=" + payload.moved +
        " -" + payload.deleted +
        " unchanged=" + payload.unchanged +
        " retried=" + payload.retried
      );
    }
    if (t === "doc_started") {
      return "[" + payload.index + "/" + payload.total + "] " + payload.kind + ": " + payload.path;
    }
    if (t === "stage_finished") {
      return payload.stage + " (" + payload.count + ") in " + Number(payload.seconds).toFixed(3) + "s — " + payload.path;
    }
    if (t === "doc_finished") {
      return payload.outcome + " in " + Number(payload.seconds).toFixed(3) + "s — " + payload.path;
    }
    if (t === "doc_failed") {
      return "FAILED at " + payload.stage + ": " + payload.path + " — " + payload.error;
    }
    if (t === "doc_deleted") {
      return "Deleted " + payload.path + " (" + payload.vectors + " vectors removed)";
    }
    if (t === "janitor_finished") {
      return (
        "Janitor: orphans=" + payload.orphans_deleted +
        ", backfilled=" + payload.backfilled +
        ", stale_repaired=" + payload.stale_repaired
      );
    }
    if (t === "run_finished") {
      var rep = payload.report || {};
      return "Run finished (ok=" + rep.ok + ", errors=" + ((rep.errors || []).length) + ")";
    }
    if (t === "job_terminated") {
      return "Job ended in state=" + payload.state + (payload.error ? " (" + payload.error + ")" : "");
    }
    return JSON.stringify(payload);
  }

  function appendLogRow(terminal, payload, autoScroll) {
    var row = document.createElement("div");
    row.className = "log-row";

    var typeEl = document.createElement("span");
    typeEl.className = "log-type log-type-" + String(payload.type || "unknown").replace(/[^a-z0-9_]/gi, "");
    typeEl.textContent = payload.type || "event";

    var runEl = document.createElement("span");
    runEl.className = "muted";
    runEl.textContent = payload.run_id ? String(payload.run_id).slice(0, 8) : "-";

    var msgEl = document.createElement("span");
    msgEl.textContent = summarizeEvent(payload);

    row.appendChild(typeEl);
    row.appendChild(runEl);
    row.appendChild(msgEl);
    terminal.appendChild(row);

    if (autoScroll && autoScroll.checked) {
      terminal.scrollTop = terminal.scrollHeight;
    }
  }

  function initLogStream() {
    var container = document.querySelector("[data-log-stream]");
    if (!container) {
      closeLogStream();
      return;
    }
    if (container === activeLogContainer && activeEventSource) {
      return;
    }
    closeLogStream();
    activeLogContainer = container;

    var url = container.getAttribute("data-stream-url");
    var singleRun = container.getAttribute("data-single-run") === "true";
    var terminal = container.querySelector(".log-terminal");
    var statusBadge = container.querySelector("[data-stream-status]");
    var autoScroll = container.querySelector("[data-auto-scroll]");
    var clearBtn = container.querySelector("[data-clear-logs]");

    if (clearBtn && !clearBtn.dataset.boundClear) {
      clearBtn.dataset.boundClear = "1";
      clearBtn.addEventListener("click", function () {
        if (terminal) terminal.textContent = "";
      });
    }

    if (!url || !terminal || typeof window.EventSource === "undefined") {
      return;
    }

    if (statusBadge) {
      statusBadge.textContent = "Connecting...";
      statusBadge.className = "badge badge-running";
    }

    var es = new EventSource(url);
    activeEventSource = es;

    es.onopen = function () {
      if (statusBadge) {
        statusBadge.textContent = "Live";
        statusBadge.className = "badge badge-succeeded";
      }
    };

    es.onerror = function () {
      if (statusBadge && es.readyState === EventSource.CLOSED) {
        statusBadge.textContent = "Closed";
        statusBadge.className = "badge badge-cancelled";
      }
    };

    SSE_EVENT_TYPES.forEach(function (evName) {
      es.addEventListener(evName, function (ev) {
        try {
          var payload = JSON.parse(ev.data);
          appendLogRow(terminal, payload, autoScroll);
          if (singleRun && evName === "job_terminated") {
            es.close();
            if (activeEventSource === es) activeEventSource = null;
            if (statusBadge) {
              statusBadge.textContent = "Finished";
              statusBadge.className = "badge badge-cancelled";
            }
          }
        } catch (_err) {
          // Ignore malformed event line
        }
      });
    });
  }

  function initDropzone() {
    var zone = document.querySelector("[data-dropzone]");
    if (!zone || zone.dataset.boundDropzone) return;
    zone.dataset.boundDropzone = "1";

    var input = zone.querySelector('input[type="file"]');
    var summary = zone.querySelector("[data-selected-files]");
    if (!input) return;

    function renderSelected(files) {
      if (!summary) return;
      if (!files || files.length === 0) {
        summary.textContent = "No files selected yet.";
        return;
      }
      var parts = [];
      for (var i = 0; i < files.length; i++) {
        parts.push(files[i].name + " (" + formatSize(files[i].size) + ")");
      }
      summary.textContent = files.length + " file(s) ready: " + parts.join(", ");
    }

    input.addEventListener("change", function () {
      renderSelected(input.files);
    });

    ["dragenter", "dragover"].forEach(function (evName) {
      zone.addEventListener(evName, function (ev) {
        ev.preventDefault();
        zone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach(function (evName) {
      zone.addEventListener(evName, function (ev) {
        ev.preventDefault();
        zone.classList.remove("dragover");
      });
    });

    zone.addEventListener("drop", function (ev) {
      if (!ev.dataTransfer || !ev.dataTransfer.files || ev.dataTransfer.files.length === 0) {
        return;
      }
      if (typeof DataTransfer !== "undefined") {
        var dt = new DataTransfer();
        for (var i = 0; i < ev.dataTransfer.files.length; i++) {
          dt.items.add(ev.dataTransfer.files[i]);
        }
        input.files = dt.files;
      }
      renderSelected(input.files);
    });
  }

  function syncStageSelect(sel) {
    var stage = sel.getAttribute("data-stage-select");
    if (!stage) return;
    var value = sel.value;

    var groups = document.querySelectorAll('[data-stage-group="' + stage + '"]');
    groups.forEach(function (group) {
      var expected = group.getAttribute("data-stage-value");
      var isHidden = expected !== value;
      group.hidden = isHidden;
      var controls = group.querySelectorAll("input, select, textarea");
      controls.forEach(function (ctrl) {
        ctrl.disabled = isHidden;
      });
    });

    var opt = sel.options && sel.selectedIndex >= 0 ? sel.options[sel.selectedIndex] : null;
    if (opt) {
      var badgeEl = document.querySelector('[data-stage-badge="' + stage + '"]');
      var badgeText = opt.getAttribute("data-badge");
      if (badgeEl && badgeText !== null) {
        badgeEl.textContent = badgeText;
        badgeEl.className = "badge " + (opt.getAttribute("data-badge-class") || "badge-info");
      }
      var descEl = document.querySelector('[data-stage-desc="' + stage + '"]');
      var descText = opt.getAttribute("data-desc");
      if (descEl && descText !== null) {
        descEl.textContent = descText;
      }
    }
  }

  function syncSubSelect(sel) {
    var subName = sel.getAttribute("data-sub-select");
    if (subName !== "semantic-provider") return;
    var value = sel.value;

    var authGroup = document.querySelector('[data-sub-group="semantic-auth"]');
    if (authGroup) {
      var hideAuth = value === "ollama";
      authGroup.hidden = hideAuth;
      authGroup.querySelectorAll("input, select, textarea").forEach(function (ctrl) {
        ctrl.disabled = hideAuth;
      });
    }

    var baseUrlInput = document.querySelector('input[name="semantic_base_url"]');
    if (baseUrlInput) {
      if (value === "ollama") {
        baseUrlInput.placeholder = "http://localhost:11434";
      } else if (value === "openrouter") {
        baseUrlInput.placeholder = "https://openrouter.ai/api/v1";
      } else {
        baseUrlInput.placeholder = "https://api.openai.com/v1";
      }
    }
  }

  function initSettingsForm() {
    document.querySelectorAll("[data-stage-select]").forEach(syncStageSelect);
    document.querySelectorAll("[data-sub-select]").forEach(syncSubSelect);
  }

  function initAll() {
    initThemeToggle();
    initDropzone();
    initLogStream();
    initSettingsForm();
  }

  document.addEventListener("change", function (evt) {
    var target = evt.target;
    if (!(target instanceof HTMLElement)) return;
    if (target.matches("[data-stage-select]")) {
      syncStageSelect(target);
    } else if (target.matches("[data-sub-select]")) {
      syncSubSelect(target);
    }
  });

  document.addEventListener("DOMContentLoaded", initAll);
  document.addEventListener("htmx:afterSwap", initAll);
  document.addEventListener("htmx:afterSettle", initSettingsForm);
  if (document.readyState !== "loading") {
    initAll();
  }
  document.addEventListener("htmx:beforeSwap", function (evt) {
    var status = evt.detail && evt.detail.xhr ? evt.detail.xhr.status : 0;
    if (status === 400 || status === 409 || status === 422 || status === 502) {
      evt.detail.shouldSwap = true;
      evt.detail.isError = false;
    }
    if (
      activeLogContainer &&
      evt.detail &&
      evt.detail.target &&
      (evt.detail.target === activeLogContainer || evt.detail.target.contains(activeLogContainer))
    ) {
      closeLogStream();
    }
  });
  window.addEventListener("beforeunload", closeLogStream);
})();
