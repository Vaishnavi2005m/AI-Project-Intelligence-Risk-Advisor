/**
 * AI Project Intelligence & Risk Advisor — Enterprise SaaS Controller
 * Preserves existing FastAPI REST APIs, multi-project isolation, Option A ingestion,
 * multi-agent intelligence, 5-dimension health scoring, and floating AI assistant.
 */

document.addEventListener("DOMContentLoaded", () => {
  const API_BASE = window.location.origin.startsWith("http")
    ? window.location.origin
    : "http://localhost:8000";
  const MAX_FILES_PER_BATCH = 6;

  const VIEW_META = {
    dashboardView: {
      title: "Dashboard",
      desc: "Platform overview, real-time portfolio metrics, and recent project activity.",
    },
    workspaceView: {
      title: "Workspace",
      desc: "Manage isolated projects, upload documents (Option A), and run AI analysis.",
    },
    insightsView: {
      title: "Project Insights",
      desc: "Extracted scope, requirements, deliverables, challenges, and blockers.",
    },
    documentationView: {
      title: "Documentation",
      desc: "Project document library and AI-generated stories, risk register, and actions.",
    },
    healthView: {
      title: "Project Health",
      desc: "Explainable 5-dimension health score grounded in project evidence.",
    },
    risksView: {
      title: "Risk Analysis",
      desc: "High, Medium, and Low risk breakdown with impacts, forecast, and mitigations.",
    },
    settingsView: {
      title: "Settings",
      desc: "Light/Dark theme persistence, layout density, and live backend configuration.",
    },
  };

  const state = {
    projects: [],
    activeProjectId: localStorage.getItem("activeProjectId") || null,
    activeProject: null,
    systemStatus: null,
    documents: [],
    analysis: null,
    documentation: null,
    health: null,
    chatMessages: [],
    queuedFiles: [],
    pendingDelete: null,
    riskFilter: "all",
    docSearch: "",
    docTypeFilter: "all",
    theme: localStorage.getItem("appTheme") === "dark" ? "dark" : "light",
    compactUi: localStorage.getItem("appCompactUi") === "true",
  };

  // Navigation & Top Header Elements
  const appSidebar = document.getElementById("appSidebar");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const sidebarToggleBtn = document.getElementById("sidebarToggleBtn");
  const sidebarCloseBtn = document.getElementById("sidebarCloseBtn");
  const sidebarProjectName = document.getElementById("sidebarProjectName");
  const sidebarProjectMeta = document.getElementById("sidebarProjectMeta");
  const sidebarEngineNote = document.getElementById("sidebarEngineNote");
  const topHeaderTitle = document.getElementById("topHeaderTitle");
  const topHeaderDesc = document.getElementById("topHeaderDesc");
  const topbarProjectText = document.getElementById("topbarProjectText");
  const themeToggleBtn = document.getElementById("themeToggleBtn");
  const themeToggleIcon = document.getElementById("themeToggleIcon");
  const themeToggleLabel = document.getElementById("themeToggleLabel");

  // Status & Toast
  const systemStatusText = document.getElementById("systemStatusText");
  const statusDot = document.getElementById("statusDot");
  const globalToast = document.getElementById("globalToast");

  // Workspace Elements
  const emptyProjectState = document.getElementById("emptyProjectState");
  const projectSelector = document.getElementById("projectSelector");
  const deleteProjectBtn = document.getElementById("deleteProjectBtn");
  const analyzeProjectBtn = document.getElementById("analyzeProjectBtn");
  const analysisProgressCard = document.getElementById("analysisProgressCard");

  // Modals
  const createProjectModal = document.getElementById("createProjectModal");
  const createProjectForm = document.getElementById("createProjectForm");
  const newProjectName = document.getElementById("newProjectName");
  const newProjectDesc = document.getElementById("newProjectDesc");
  const docDetailModal = document.getElementById("docDetailModal");
  const docDetailBody = document.getElementById("docDetailBody");
  const deleteModal = document.getElementById("deleteModal");
  const deleteModalMessage = document.getElementById("deleteModalMessage");
  const confirmDeleteBtn = document.getElementById("confirmDeleteBtn");

  // Upload DOM
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const uploadQueueBox = document.getElementById("uploadQueueBox");
  const queueCountText = document.getElementById("queueCountText");
  const uploadQueueList = document.getElementById("uploadQueueList");
  const uploadProgressWrap = document.getElementById("uploadProgressWrap");
  const uploadProgressFill = document.getElementById("uploadProgressFill");
  const uploadProgressText = document.getElementById("uploadProgressText");
  const uploadAllBtn = document.getElementById("uploadAllBtn");
  const uploadFeedback = document.getElementById("uploadFeedback");

  // Action Controls
  const qaAnalyzeBtn = document.getElementById("qaAnalyzeBtn");
  const refreshInsightsBtn = document.getElementById("refreshInsightsBtn");
  const reanalyzeRisksBtn = document.getElementById("reanalyzeRisksBtn");
  const regenDocsBtn = document.getElementById("regenDocsBtn");
  const exportDocsMdBtn = document.getElementById("exportDocsMdBtn");
  const exportDocsJsonBtn = document.getElementById("exportDocsJsonBtn");
  const recalcHealthBtn = document.getElementById("recalcHealthBtn");
  const docSearchInput = document.getElementById("docSearchInput");
  const docTypeFilter = document.getElementById("docTypeFilter");
  const compactModeToggle = document.getElementById("compactModeToggle");

  // Floating AI Assistant DOM
  const assistantLauncherBtn = document.getElementById("assistantLauncherBtn");
  const assistantPopup = document.getElementById("assistantPopup");
  const assistantBody = document.getElementById("assistantBody");
  const assistantProjectName = document.getElementById("assistantProjectName");
  const assistantWelcomeProject = document.getElementById("assistantWelcomeProject");
  const assistantMessages = document.getElementById("assistantMessages");
  const assistantLoading = document.getElementById("assistantLoading");
  const assistantForm = document.getElementById("assistantForm");
  const assistantInput = document.getElementById("assistantInput");
  const assistantSendBtn = document.getElementById("assistantSendBtn");
  const assistantMinimizeBtn = document.getElementById("assistantMinimizeBtn");
  const assistantCloseBtn = document.getElementById("assistantCloseBtn");
  const assistantClearBtn = document.getElementById("assistantClearBtn");

  // ------------------------------------------------------------------ Theme & Density
  function applyTheme(theme) {
    const clean = theme === "dark" ? "dark" : "light";
    state.theme = clean;
    document.documentElement.setAttribute("data-theme", clean);
    try {
      localStorage.setItem("appTheme", clean);
    } catch {}

    if (themeToggleIcon && themeToggleLabel) {
      themeToggleIcon.innerHTML = clean === "dark" ? "&#9728;" : "&#9789;";
      themeToggleLabel.textContent = clean === "dark" ? "Light" : "Dark";
    }
    document.querySelectorAll("[data-set-theme]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.setTheme === clean);
    });
  }

  function applyCompactMode(enabled) {
    state.compactUi = Boolean(enabled);
    document.documentElement.classList.toggle("compact-ui", state.compactUi);
    try {
      localStorage.setItem("appCompactUi", String(state.compactUi));
    } catch {}
    if (compactModeToggle) compactModeToggle.checked = state.compactUi;
  }

  applyTheme(state.theme);
  applyCompactMode(state.compactUi);

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      applyTheme(state.theme === "dark" ? "light" : "dark");
    });
  }
  document.querySelectorAll("[data-set-theme]").forEach((btn) => {
    btn.addEventListener("click", () => applyTheme(btn.dataset.setTheme));
  });
  if (compactModeToggle) {
    compactModeToggle.addEventListener("change", (e) => applyCompactMode(e.target.checked));
  }

  // ------------------------------------------------------------------ Sidebar & Navigation
  function closeMobileSidebar() {
    if (appSidebar) appSidebar.classList.remove("open");
    if (sidebarBackdrop) sidebarBackdrop.classList.add("hidden");
  }

  if (sidebarToggleBtn) {
    sidebarToggleBtn.addEventListener("click", () => {
      appSidebar?.classList.add("open");
      sidebarBackdrop?.classList.remove("hidden");
    });
  }
  if (sidebarCloseBtn) sidebarCloseBtn.addEventListener("click", closeMobileSidebar);
  if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeMobileSidebar);

  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  document.querySelectorAll("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.jump));
  });
  document.querySelectorAll(".subtab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const parent = btn.closest(".view") || document;
      parent.querySelectorAll(".subtab").forEach((b) => b.classList.remove("active"));
      parent.querySelectorAll(".subtab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(btn.dataset.subtab);
      if (target) target.classList.add("active");
    });
  });

  // Risk Filter Pills
  document.querySelectorAll("[data-risk-filter]").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.riskFilter = pill.dataset.riskFilter;
      document.querySelectorAll("[data-risk-filter]").forEach((p) => {
        p.classList.toggle("active", p.dataset.riskFilter === state.riskFilter);
      });
      renderRisksView();
    });
  });

  // Document Library Search & Filter
  if (docSearchInput) {
    docSearchInput.addEventListener("input", (e) => {
      state.docSearch = e.target.value.trim().toLowerCase();
      renderDocumentLibrary();
    });
  }
  if (docTypeFilter) {
    docTypeFilter.addEventListener("change", (e) => {
      state.docTypeFilter = e.target.value;
      renderDocumentLibrary();
    });
  }

  // ------------------------------------------------------------------ Project Modals & Delete
  projectSelector.addEventListener("change", async (e) => {
    await selectProject(e.target.value);
  });

  [
    document.getElementById("openCreateProjectBtn"),
    document.getElementById("emptyCreateProjectBtn"),
    document.getElementById("dashCreateProjectBtn"),
  ].forEach((btn) => {
    if (!btn) return;
    btn.addEventListener("click", () => {
      newProjectName.value = "";
      newProjectDesc.value = "";
      createProjectModal.classList.remove("hidden");
      newProjectName.focus();
    });
  });

  [
    document.getElementById("closeCreateModalBtn"),
    document.getElementById("cancelCreateModalBtn"),
  ].forEach((btn) => btn?.addEventListener("click", () => createProjectModal.classList.add("hidden")));

  [
    document.getElementById("closeDocDetailBtn"),
    document.getElementById("doneDocDetailBtn"),
  ].forEach((btn) => btn?.addEventListener("click", () => docDetailModal.classList.add("hidden")));

  [
    document.getElementById("closeDeleteModalBtn"),
    document.getElementById("cancelDeleteBtn"),
  ].forEach((btn) =>
    btn?.addEventListener("click", () => {
      state.pendingDelete = null;
      deleteModal.classList.add("hidden");
    })
  );

  createProjectForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = newProjectName.value.trim();
    const description = newProjectDesc.value.trim();
    if (!name) return;

    try {
      const res = await fetch(`${API_BASE}/api/projects`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, description }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to create project.");
      createProjectModal.classList.add("hidden");
      showToast(`Project "${data.project.name}" created.`);
      await loadProjects(data.project.id);
      await fetchSystemStatus();
    } catch (err) {
      showToast(err.message, true);
    }
  });

  deleteProjectBtn.addEventListener("click", () => {
    if (!state.activeProject) return;
    state.pendingDelete = {
      type: "project",
      projectId: state.activeProject.id,
      label: state.activeProject.name,
    };
    deleteModalMessage.textContent = `Delete "${state.activeProject.name}" and permanently remove all its uploaded documents, analyses, generated reports, and chat history?`;
    deleteModal.classList.remove("hidden");
  });

  confirmDeleteBtn.addEventListener("click", async () => {
    if (!state.pendingDelete) return;
    const { type, projectId, docId, label } = state.pendingDelete;
    try {
      if (type === "project") {
        const res = await fetch(`${API_BASE}/api/projects/${encodeURIComponent(projectId)}`, {
          method: "DELETE",
        });
        if (!res.ok) throw new Error("Could not delete project.");
        if (state.activeProjectId === projectId) {
          state.activeProjectId = null;
          localStorage.removeItem("activeProjectId");
        }
        showToast(`Deleted project "${label}".`);
        await loadProjects();
        await fetchSystemStatus();
      } else if (type === "document") {
        const res = await fetch(
          `${API_BASE}/api/projects/${encodeURIComponent(projectId)}/documents/${encodeURIComponent(docId)}`,
          { method: "DELETE" }
        );
        if (!res.ok) throw new Error("Could not remove document.");
        showToast(`Removed "${label}" from the project knowledge base.`);
        await loadProjects(state.activeProjectId);
        await fetchSystemStatus();
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      state.pendingDelete = null;
      deleteModal.classList.add("hidden");
    }
  });

  // ------------------------------------------------------------------ Multi-File Drag & Drop (Max 6)
  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
    });
  });

  dropZone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files?.length) queueFiles(e.dataTransfer.files);
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.length) {
      queueFiles(e.target.files);
      fileInput.value = "";
    }
  });

  document.getElementById("clearQueueBtn").addEventListener("click", () => {
    state.queuedFiles = [];
    renderUploadQueue();
  });

  function queueFiles(fileList) {
    uploadFeedback.classList.add("hidden");
    const allowed = [".pdf", ".docx", ".csv", ".txt"];
    const warnings = [];

    for (const f of Array.from(fileList)) {
      if (state.queuedFiles.length >= MAX_FILES_PER_BATCH) {
        warnings.push(`Maximum ${MAX_FILES_PER_BATCH} documents per upload batch`);
        break;
      }
      const ext = "." + f.name.split(".").pop().toLowerCase();
      if (!allowed.includes(ext)) {
        warnings.push(`${f.name} (unsupported format)`);
      } else if (f.size > 25 * 1024 * 1024) {
        warnings.push(`${f.name} (exceeds 25MB)`);
      } else {
        state.queuedFiles.push(f);
      }
    }

    if (warnings.length) {
      showUploadFeedback("error", warnings.join(" | "));
    }
    renderUploadQueue();
  }

  function renderUploadQueue() {
    if (!state.queuedFiles.length) {
      uploadQueueBox.classList.add("hidden");
      uploadQueueList.innerHTML = "";
      return;
    }
    uploadQueueBox.classList.remove("hidden");
    queueCountText.textContent = `${state.queuedFiles.length} / ${MAX_FILES_PER_BATCH} file(s) selected`;
    uploadQueueList.innerHTML = state.queuedFiles
      .map(
        (f, i) => `
      <li class="queue-item">
        <span><strong>${esc(f.name)}</strong> <span class="muted-text">(${formatBytes(f.size)})</span></span>
        <button type="button" class="btn-icon-close" data-remove-q="${i}" title="Remove">&times;</button>
      </li>`
      )
      .join("");
    uploadQueueList.querySelectorAll("[data-remove-q]").forEach((b) => {
      b.addEventListener("click", () => {
        state.queuedFiles.splice(Number(b.dataset.removeQ), 1);
        renderUploadQueue();
      });
    });
  }

  uploadAllBtn.addEventListener("click", async () => {
    if (!state.activeProjectId) {
      showToast("Create or select a project first.", true);
      return;
    }
    if (!state.queuedFiles.length) return;

    setUploading(true);
    uploadFeedback.classList.add("hidden");
    uploadProgressWrap.classList.remove("hidden");
    uploadProgressFill.style.width = "25%";
    uploadProgressText.textContent = `Processing & verifying ${state.queuedFiles.length} document(s)...`;

    const formData = new FormData();
    state.queuedFiles.forEach((f) => formData.append("files", f));

    try {
      const res = await fetch(
        `${API_BASE}/api/projects/${encodeURIComponent(state.activeProjectId)}/upload`,
        { method: "POST", body: formData }
      );
      const data = await res.json();
      uploadProgressFill.style.width = "100%";

      if (!res.ok) {
        const msg = data.detail?.message || data.detail || "Upload failed.";
        throw new Error(msg);
      }

      const dupNote = data.duplicate_count
        ? ` (${data.duplicate_count} duplicate skipped)`
        : "";
      uploadProgressText.textContent = `Processed ${data.uploaded_count} document(s)${dupNote}.`;
      showUploadFeedback(
        "success",
        `Processed ${data.uploaded_count} document(s)${dupNote}. Project knowledge base now contains ${data.vector_chunk_count} indexed section(s).`
      );
      state.queuedFiles = [];
      renderUploadQueue();
      await loadProjects(state.activeProjectId);
      await fetchSystemStatus();
    } catch (err) {
      uploadProgressText.textContent = "Upload could not be completed.";
      showUploadFeedback("error", err.message);
      await refreshActiveProject();
    } finally {
      setUploading(false);
    }
  });

  // ------------------------------------------------------------------ Analysis & Documentation Actions
  async function runProjectAnalysis() {
    if (!state.activeProjectId) {
      showToast("Create or select a project first.", true);
      switchView("workspaceView");
      return;
    }
    setAnalyzing(true);
    analysisProgressCard.classList.remove("hidden");
    try {
      const pid = encodeURIComponent(state.activeProjectId);
      const res = await fetch(`${API_BASE}/api/projects/${pid}/analyze`, { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Analysis failed.");

      await fetch(`${API_BASE}/api/projects/${pid}/documentation/generate`, { method: "POST" });
      await loadProjects(state.activeProjectId);
      await fetchSystemStatus();
      showToast("Analysis, risk evaluation, health scoring, and documentation completed.");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      analysisProgressCard.classList.add("hidden");
      setAnalyzing(false);
    }
  }

  analyzeProjectBtn.addEventListener("click", runProjectAnalysis);
  qaAnalyzeBtn?.addEventListener("click", runProjectAnalysis);
  refreshInsightsBtn?.addEventListener("click", runProjectAnalysis);
  reanalyzeRisksBtn?.addEventListener("click", runProjectAnalysis);

  regenDocsBtn.addEventListener("click", async () => {
    if (!state.activeProjectId) {
      showToast("Select a project first.", true);
      return;
    }
    regenDocsBtn.disabled = true;
    document.getElementById("regenDocsText").textContent = "Regenerating...";
    document.getElementById("regenDocsSpinner").classList.remove("hidden");
    try {
      const res = await fetch(
        `${API_BASE}/api/projects/${encodeURIComponent(state.activeProjectId)}/documentation/generate?regenerate=true`,
        { method: "POST" }
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Regeneration failed.");
      await refreshActiveProject();
      showToast("Documentation regenerated from latest project evidence.");
    } catch (err) {
      showToast(err.message, true);
    } finally {
      regenDocsBtn.disabled = false;
      document.getElementById("regenDocsText").textContent = "Regenerate AI Docs";
      document.getElementById("regenDocsSpinner").classList.add("hidden");
    }
  });

  exportDocsJsonBtn.addEventListener("click", () => {
    const doc = state.documentation?.documentation;
    if (!doc) {
      showToast("Generate documentation first before exporting.", true);
      return;
    }
    downloadBlob(
      JSON.stringify(doc, null, 2),
      `${doc.project_id || "project"}-documentation.json`,
      "application/json"
    );
  });

  exportDocsMdBtn.addEventListener("click", () => {
    const doc = state.documentation?.documentation;
    if (!doc) {
      showToast("Generate documentation first before exporting.", true);
      return;
    }
    const md = [
      `# ${doc.project_name || doc.project_id} — Generated Documentation`,
      "",
      "## A. User Stories",
      ...(doc.user_stories || []).map(
        (u) =>
          `### ${u.story_id} (${u.priority})\n- **Role:** ${u.user_role}\n- **Story:** ${u.user_story}\n- **Acceptance Criteria:** ${(u.acceptance_criteria || []).join("; ")}\n- **Evidence:** ${(u.source_evidence || []).join(", ")}`
      ),
      "",
      "## B. Risk Register",
      ...(doc.risk_register || []).map(
        (r) =>
          `- **${r.risk_id} [${r.severity} | ${r.risk_category}]**: ${r.risk_description} | **Mitigation:** ${r.mitigation_strategy} | **Owner:** ${r.responsible_person || "Not specified"}`
      ),
      "",
      "## C. Action Items",
      ...(doc.action_items || []).map(
        (a) =>
          `- **${a.action_id} [${a.priority} | ${a.status}]**: ${a.action_description} | **Assigned:** ${a.assigned_person || "Unassigned"} | **Due:** ${a.due_date || "Not specified"} | **Related Blocker:** ${a.related_blocker || "None"}`
      ),
    ].join("\n");
    downloadBlob(md, `${doc.project_id || "project"}-documentation.md`, "text/markdown");
  });

  recalcHealthBtn.addEventListener("click", async () => {
    if (!state.activeProjectId) {
      showToast("Select a project first.", true);
      return;
    }
    recalcHealthBtn.disabled = true;
    document.getElementById("recalcHealthText").textContent = "Recalculating...";
    document.getElementById("recalcHealthSpinner").classList.remove("hidden");
    try {
      const res = await fetch(
        `${API_BASE}/api/projects/${encodeURIComponent(state.activeProjectId)}/health?reanalyze=true`,
        { method: "POST" }
      );
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Health calculation failed.");
      await refreshActiveProject();
      showToast(`Project health recalculated: ${data.overall_score}/100 (${data.status}).`);
    } catch (err) {
      showToast(err.message, true);
    } finally {
      recalcHealthBtn.disabled = false;
      document.getElementById("recalcHealthText").textContent = "Recalculate Health";
      document.getElementById("recalcHealthSpinner").classList.add("hidden");
    }
  });

  // ------------------------------------------------------------------ Floating AI Project Assistant
  assistantLauncherBtn.addEventListener("click", () => {
    assistantPopup.classList.remove("hidden");
    assistantBody.classList.remove("minimized");
    assistantLauncherBtn.classList.add("hidden");
    assistantInput.focus();
  });

  assistantCloseBtn.addEventListener("click", () => {
    assistantPopup.classList.add("hidden");
    assistantLauncherBtn.classList.remove("hidden");
  });

  assistantMinimizeBtn.addEventListener("click", () => {
    assistantBody.classList.toggle("minimized");
  });

  document.querySelectorAll("#assistantSuggestions .chip-btn").forEach((chip) => {
    chip.addEventListener("click", () => {
      assistantInput.value = chip.dataset.q;
      assistantForm.requestSubmit();
    });
  });

  assistantClearBtn.addEventListener("click", async () => {
    if (!state.activeProjectId) return;
    await fetch(`${API_BASE}/api/projects/${encodeURIComponent(state.activeProjectId)}/chat`, {
      method: "DELETE",
    });
    state.chatMessages = [];
    renderAssistantMessages();
    showToast("Cleared project assistant history.");
  });

  assistantInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      assistantForm.requestSubmit();
    }
  });

  assistantForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.activeProjectId) {
      showToast("Create or select a project before asking questions.", true);
      return;
    }
    const q = assistantInput.value.trim();
    if (!q) return;

    assistantInput.value = "";
    assistantSendBtn.disabled = true;
    assistantLoading.classList.remove("hidden");
    state.chatMessages.push({ role: "user", content: q, sources: [] });
    renderAssistantMessages();

    try {
      const res = await fetch(
        `${API_BASE}/api/projects/${encodeURIComponent(state.activeProjectId)}/chat`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question: q }),
        }
      );
      const data = await res.json();
      if (!res.ok) {
        const errText =
          typeof data.detail === "string"
            ? data.detail
            : data.detail?.message || "Assistant request failed.";
        throw new Error(errText);
      }
      state.chatMessages.push({
        role: "assistant",
        content: data.answer,
        sources: data.sources || [],
      });
    } catch (err) {
      state.chatMessages.push({
        role: "assistant",
        content: err.message || "Unable to reach the AI service right now.",
        sources: [],
        isError: true,
      });
    } finally {
      assistantLoading.classList.add("hidden");
      assistantSendBtn.disabled = false;
      renderAssistantMessages();
    }
  });

  // ------------------------------------------------------------------ Data Loaders
  async function fetchSystemStatus() {
    try {
      const res = await fetch(`${API_BASE}/api/status`);
      if (!res.ok) throw new Error();
      const data = await res.json();
      state.systemStatus = data;
      statusDot.classList.remove("offline");
      systemStatusText.textContent = `Service Online`;
      if (sidebarEngineNote) {
        sidebarEngineNote.textContent = `AI Engine: ${(data.llm_provider || "ready").toUpperCase()}`;
      }
      renderSettings(data);
      renderDashboard();
    } catch {
      state.systemStatus = null;
      statusDot.classList.add("offline");
      systemStatusText.textContent = "Service Offline";
      renderSettings(null);
    }
  }

  async function loadProjects(preferredId = null) {
    try {
      const res = await fetch(`${API_BASE}/api/projects`);
      const data = await res.json();
      state.projects = data.projects || [];
      renderProjectSelector();

      if (!state.projects.length) {
        state.activeProjectId = null;
        state.activeProject = null;
        state.documents = [];
        state.analysis = null;
        state.documentation = null;
        state.health = null;
        state.chatMessages = [];
        emptyProjectState.classList.remove("hidden");
        document.getElementById("projectMetaPanel").classList.add("hidden");
        deleteProjectBtn.classList.add("hidden");
        renderAllViews();
        return;
      }

      emptyProjectState.classList.add("hidden");
      const targetId =
        (preferredId && state.projects.some((p) => p.id === preferredId) && preferredId) ||
        (state.activeProjectId &&
          state.projects.some((p) => p.id === state.activeProjectId) &&
          state.activeProjectId) ||
        state.projects[0].id;

      await selectProject(targetId);
    } catch (err) {
      showToast(`Failed to load projects: ${err.message}`, true);
    }
  }

  async function selectProject(projectId) {
    if (!projectId) return;
    state.activeProjectId = projectId;
    localStorage.setItem("activeProjectId", projectId);
    projectSelector.value = projectId;
    await refreshActiveProject();
  }

  async function refreshActiveProject() {
    if (!state.activeProjectId) return;
    const pid = encodeURIComponent(state.activeProjectId);
    const [detailRes, chatRes] = await Promise.all([
      fetch(`${API_BASE}/api/projects/${pid}`),
      fetch(`${API_BASE}/api/projects/${pid}/chat`),
    ]);
    if (!detailRes.ok) return;
    const detail = await detailRes.json();
    state.activeProject = detail.project;
    state.documents = detail.documents || [];
    state.analysis = detail.analysis || null;
    state.documentation = detail.documentation || null;
    state.health = detail.health || null;
    if (chatRes.ok) {
      const chatData = await chatRes.json();
      state.chatMessages = chatData.messages || [];
    }
    renderAllViews();
  }

  function renderAllViews() {
    syncProjectChrome();
    renderDashboard();
    renderWorkspace();
    renderInsights();
    renderDocumentation();
    renderHealth();
    renderRisksView();
    renderAssistantHeaderAndChat();
  }

  function syncProjectChrome() {
    const p = state.activeProject;
    if (!p) {
      if (sidebarProjectName) sidebarProjectName.textContent = "No project selected";
      if (sidebarProjectMeta) sidebarProjectMeta.textContent = "0 docs • 0 sections";
      if (topbarProjectText) topbarProjectText.textContent = "No Project Selected";
      return;
    }
    const chunks = p.vector_chunk_count ?? p.total_chunks ?? 0;
    if (sidebarProjectName) sidebarProjectName.textContent = p.name;
    if (sidebarProjectMeta) sidebarProjectMeta.textContent = `${state.documents.length} docs • ${chunks} sections`;
    if (topbarProjectText) topbarProjectText.textContent = p.name;
  }

  function renderProjectSelector() {
    if (!state.projects.length) {
      projectSelector.innerHTML = `<option value="">No projects created</option>`;
      projectSelector.disabled = true;
      return;
    }
    projectSelector.disabled = false;
    projectSelector.innerHTML = state.projects
      .map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`)
      .join("");
    if (state.activeProjectId) projectSelector.value = state.activeProjectId;
  }

  // ------------------------------------------------------------------ 1. Dashboard Renderer
  function renderDashboard() {
    const projects = state.projects || [];
    const totalProjects = projects.length;
    const analyzedCount = projects.filter((p) => p.analyzed_at).length;
    const totalDocs = projects.reduce((acc, p) => acc + (Number(p.document_count) || 0), 0);
    const totalChunks =
      state.systemStatus?.total_indexed_chunks ??
      projects.reduce((acc, p) => acc + (Number(p.vector_chunk_count ?? p.total_chunks) || 0), 0);

    document.getElementById("kpiTotalProjects").textContent = totalProjects;
    document.getElementById("kpiProjectsFoot").textContent = totalProjects
      ? `${analyzedCount} project(s) analyzed`
      : "Create a project to begin";

    document.getElementById("kpiTotalDocuments").textContent = totalDocs;
    document.getElementById("kpiDocumentsFoot").textContent = state.activeProject
      ? `${state.documents.length} in active project`
      : "No project selected";

    document.getElementById("kpiTotalChunks").textContent = totalChunks;
    document.getElementById("kpiChunksFoot").textContent = totalChunks
      ? "Indexed document sections"
      : "Upload documents to index";

    const p = state.activeProject;
    const activeBadge = document.getElementById("dashActiveProjectBadge");
    document.getElementById("dashActiveProjectName").textContent = p ? p.name : "None selected";
    if (p) {
      activeBadge.textContent = `${state.documents.length} docs • ${p.vector_chunk_count ?? 0} sections`;
      activeBadge.classList.remove("hidden");
    } else {
      activeBadge.classList.add("hidden");
    }

    const activeHealth = state.health?.health || state.analysis?.dossier?.health_report;
    const kpiHealthVal = document.getElementById("kpiHealthStatus");
    const kpiHealthFoot = document.getElementById("kpiHealthFoot");
    if (activeHealth) {
      kpiHealthVal.textContent = `${activeHealth.overall_score}/100`;
      kpiHealthFoot.textContent = `${activeHealth.status} (${p?.name || "Active project"})`;
    } else if (p && p.health_score !== null && p.health_score !== undefined) {
      kpiHealthVal.textContent = `${p.health_score}/100`;
      kpiHealthFoot.textContent = `${p.health_label || "Analyzed"} (${p.name})`;
    } else {
      kpiHealthVal.textContent = "Not Analyzed";
      kpiHealthFoot.textContent = p ? `Run Analyze Project on ${p.name}` : "Select or create a project";
    }

    document.getElementById("dashProjectCountBadge").textContent = totalProjects;
    const projListEl = document.getElementById("dashProjectList");
    if (!projects.length) {
      projListEl.innerHTML = `<div class="empty-inline">No projects created yet. Click <strong>+ Create Project</strong> above to start.</div>`;
    } else {
      projListEl.innerHTML = projects
        .map((proj) => {
          const isCurrent = proj.id === state.activeProjectId;
          const hasScore = proj.health_score !== null && proj.health_score !== undefined && proj.analyzed_at;
          const badgeCls = !hasScore
            ? "badge-neutral"
            : proj.health_score >= 80
            ? "badge-healthy"
            : proj.health_score >= 60
            ? "badge-attention"
            : "badge-risk";
          const badgeText = hasScore ? `${proj.health_score}/100 • ${proj.health_label}` : "Pending Analysis";
          return `
          <button type="button" class="portfolio-item ${isCurrent ? "active" : ""}" data-select-proj="${esc(proj.id)}">
            <div>
              <div class="portfolio-item-title">${esc(proj.name)}</div>
              <div class="portfolio-item-sub">${proj.document_count ?? 0} docs &bull; ${proj.vector_chunk_count ?? proj.total_chunks ?? 0} sections &bull; Created ${formatDate(proj.created_at)}</div>
            </div>
            <span class="badge ${badgeCls}">${esc(badgeText)}</span>
          </button>`;
        })
        .join("");

      projListEl.querySelectorAll("[data-select-proj]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          await selectProject(btn.dataset.selectProj);
          switchView("workspaceView");
        });
      });
    }

    // Recent Activity derived strictly from actual backend timestamps
    const events = [];
    projects.forEach((proj) => {
      if (proj.created_at) {
        events.push({
          ts: proj.created_at,
          text: `Created project <strong>${esc(proj.name)}</strong>`,
        });
      }
      if (proj.analyzed_at) {
        events.push({
          ts: proj.analyzed_at,
          text: `Analyzed <strong>${esc(proj.name)}</strong> (${proj.health_score ?? "--"}/100 ${esc(proj.health_label || "")})`,
        });
      }
    });
    if (p) {
      state.documents.forEach((doc) => {
        if (doc.uploaded_at) {
          events.push({
            ts: doc.uploaded_at,
            text: `Document <strong>${esc(doc.filename)}</strong> (${esc(doc.file_type)}) &rarr; ${esc(doc.status)}`,
          });
        }
      });
      if (state.documentation?.generated_at) {
        events.push({
          ts: state.documentation.generated_at,
          text: `Generated documentation bundle for <strong>${esc(p.name)}</strong>`,
        });
      }
    }
    events.sort((a, b) => String(b.ts).localeCompare(String(a.ts)));

    const actEl = document.getElementById("dashActivityList");
    if (!events.length) {
      actEl.innerHTML = `<div class="empty-inline">No recorded project activity yet.</div>`;
    } else {
      actEl.innerHTML = events
        .slice(0, 7)
        .map(
          (ev) => `
          <div class="activity-row">
            <span>${ev.text}</span>
            <span class="activity-time">${formatDate(ev.ts)}</span>
          </div>`
        )
        .join("");
    }
  }

  // ------------------------------------------------------------------ 2. Workspace Renderer
  function renderWorkspace() {
    const p = state.activeProject;
    const metaPanel = document.getElementById("projectMetaPanel");
    if (!p) {
      metaPanel.classList.add("hidden");
      deleteProjectBtn.classList.add("hidden");
      document.getElementById("wsVectorDocsCount").textContent = "0";
      document.getElementById("wsVectorChunksCount").textContent = "0";
      document.getElementById("wsVectorStatusText").textContent = "No project selected";
      document.getElementById("documentsTableBody").innerHTML =
        `<tr><td colspan="7" class="empty-cell">Create or select a project to upload documents.</td></tr>`;
      document.getElementById("workspaceSummaryCard").classList.add("hidden");
      return;
    }

    const chunks = p.vector_chunk_count ?? p.total_chunks ?? 0;
    const indexedDocs = state.documents.filter((d) => d.status === "indexed").length;

    metaPanel.classList.remove("hidden");
    deleteProjectBtn.classList.remove("hidden");
    document.getElementById("wsProjectName").textContent = p.name;
    document.getElementById("wsProjectDesc").textContent = p.description || "No description provided.";
    document.getElementById("wsProjectId").textContent = p.id;
    document.getElementById("wsProjectDate").textContent = formatDate(p.created_at);
    document.getElementById("wsProjectChunks").textContent = chunks;
    document.getElementById("insightsProjectName").textContent = p.name;

    document.getElementById("wsVectorDocsCount").textContent = indexedDocs;
    document.getElementById("wsVectorChunksCount").textContent = chunks;
    document.getElementById("wsVectorStatusText").textContent =
      chunks > 0 ? "Indexed & Ready for AI Analysis" : "Awaiting Document Upload";

    document.getElementById("uploadCardTitle").textContent = state.documents.length
      ? "Add More Documents"
      : "Upload Project Documents";
    document.getElementById("dropPromptAction").textContent = state.documents.length
      ? "Click to browse up to 6 more files"
      : "Click to browse up to 6 files";
    document.getElementById("docCountBadge").textContent = `${state.documents.length} document(s)`;

    const tbody = document.getElementById("documentsTableBody");
    if (!state.documents.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No documents indexed for this project yet.</td></tr>`;
    } else {
      tbody.innerHTML = state.documents
        .map((doc) => {
          const isFailed = doc.status === "failed";
          const statusLabel = isFailed
            ? "Failed (Temp Retained)"
            : doc.verified
            ? "Indexed & Verified"
            : "Indexed";
          const statusCls = isFailed ? "badge-danger" : "badge-healthy";
          return `
          <tr>
            <td><strong>${esc(doc.filename)}</strong></td>
            <td><span class="badge badge-indigo">${esc(doc.file_type)}</span></td>
            <td>${formatBytes(doc.file_size || 0)}</td>
            <td>${doc.chunks_count ?? 0}</td>
            <td>${formatDate(doc.uploaded_at)}</td>
            <td><span class="badge ${statusCls}">${statusLabel}</span></td>
            <td><button type="button" class="btn btn-outline btn-sm" data-del-doc="${esc(doc.id)}" data-del-name="${esc(doc.filename)}">Remove</button></td>
          </tr>`;
        })
        .join("");

      bindDeleteDocButtons(tbody);
    }

    const summaryCard = document.getElementById("workspaceSummaryCard");
    const d = state.analysis?.dossier;
    if (!d) {
      summaryCard.classList.add("hidden");
    } else {
      summaryCard.classList.remove("hidden");
      const score = state.health?.overall_score ?? d.health_score ?? 0;
      const status = state.health?.status ?? d.health_label ?? "Needs Attention";
      const badge = document.getElementById("wsHealthBadge");
      badge.textContent = status;
      badge.className = `badge ${score >= 80 ? "badge-healthy" : score >= 60 ? "badge-attention" : "badge-risk"}`;
      document.getElementById("wsSummaryHealth").textContent = `${score}/100`;
      document.getElementById("wsSummaryDeliverables").textContent = d.scope?.deliverables?.length || 0;
      document.getElementById("wsSummaryRisks").textContent = d.risks?.risks?.length || 0;
      document.getElementById("wsSummaryBlockers").textContent = d.blockers?.blockers?.length || 0;
      document.getElementById("wsSummaryGoal").textContent =
        d.scope?.project_goal || "Analysis complete. Explore Project Insights, Risk Analysis, Documentation, and Project Health.";
      document.getElementById("wsSummaryTimestamp").textContent = `Last analyzed: ${formatDate(state.analysis.analyzed_at)}`;
    }
  }

  function bindDeleteDocButtons(container) {
    container.querySelectorAll("[data-del-doc]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.pendingDelete = {
          type: "document",
          projectId: state.activeProjectId,
          docId: btn.dataset.delDoc,
          label: btn.dataset.delName,
        };
        deleteModalMessage.textContent = `Remove "${btn.dataset.delName}" from "${state.activeProject?.name || "this project"}" and clear it from the project knowledge base?`;
        deleteModal.classList.remove("hidden");
      });
    });
  }

  // ------------------------------------------------------------------ 3. Project Insights Renderer
  function renderInsights() {
    const d = state.analysis?.dossier;
    const scopeArea = document.getElementById("scopeResultArea");
    const riskArea = document.getElementById("riskResultArea");
    const blockerArea = document.getElementById("blockerResultArea");

    if (!d) {
      scopeArea.innerHTML = `<div class="card empty-card">Run <strong>Analyze Project</strong> from Workspace or click <strong>Analyze / Refresh Insights</strong> above to inspect scope and deliverables.</div>`;
      riskArea.innerHTML = `<div class="card empty-card">Run <strong>Analyze Project</strong> to inspect challenges, dependencies, and delivery forecasts.</div>`;
      blockerArea.innerHTML = `<div class="card empty-card">Run <strong>Analyze Project</strong> to inspect blockers, pending decisions, and action items.</div>`;
      return;
    }

    const scope = d.scope || {};
    const missing = d.missing_or_unclear_requirements || [];
    const insights = d.progress_insights || [];
    const roles = Object.entries(scope.roles_and_responsibilities || {});
    scopeArea.innerHTML = `
      <div class="card">
        <h3 class="card-title">Project Summary &amp; Extracted Scope</h3>
        <p class="muted-text" style="margin-top:6px;"><strong>Goal:</strong> ${esc(scope.project_goal || "Not explicitly documented")}</p>
        ${
          insights.length
            ? `<div style="margin-top:12px;"><strong style="font-size:0.84rem;">Key Observations:</strong><ul class="bullet-list" style="margin-top:6px;">${insights
                .map((item) => `<li>${esc(item)}</li>`)
                .join("")}</ul></div>`
            : ""
        }
      </div>
      <div class="two-col-grid">
        <div class="card">
          <h3 class="card-title">Project Requirements (In Scope)</h3>
          ${
            scope.in_scope?.length
              ? `<ul class="bullet-list" style="margin-top:8px;">${scope.in_scope.map((i) => `<li>${esc(i)}</li>`).join("")}</ul>`
              : `<p class="muted-text" style="margin-top:8px;">No explicit in-scope requirements extracted.</p>`
          }
        </div>
        <div class="card">
          <h3 class="card-title">Missing or Unclear Requirements</h3>
          ${
            missing.length
              ? `<ul class="bullet-list" style="margin-top:8px;">${missing.map((m) => `<li>${esc(m)}</li>`).join("")}</ul>`
              : `<p class="muted-text" style="margin-top:8px;">No missing requirements or ambiguities flagged.</p>`
          }
        </div>
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Expected Deliverables (${scope.deliverables?.length || 0})</h3>
        ${
          scope.deliverables?.length
            ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>Deliverable</th><th>Description</th><th>Owner</th><th>Target Date</th><th>Status</th></tr></thead><tbody>
              ${scope.deliverables
                .map(
                  (del) => `<tr>
                    <td><strong>${esc(del.title)}</strong></td>
                    <td>${esc(del.description || "-")}</td>
                    <td>${esc(del.owner || "Not specified")}</td>
                    <td>${esc(del.due_date || "TBD")}</td>
                    <td><span class="badge badge-indigo">${esc(del.status || "Planned")}</span></td>
                  </tr>`
                )
                .join("")}
            </tbody></table></div>`
            : `<p class="muted-text">No deliverables found in uploaded documents.</p>`
        }
      </div>
      ${
        roles.length
          ? `<div class="card"><h3 class="card-title" style="margin-bottom:8px;">Roles &amp; Responsibilities</h3><ul class="bullet-list">${roles
              .map(([r, desc]) => `<li><strong>${esc(r)}:</strong> ${esc(desc)}</li>`)
              .join("")}</ul></div>`
          : ""
      }
    `;

    const risks = d.risks?.risks || [];
    const forecast = d.risks?.delivery_forecast || {};
    riskArea.innerHTML = `
      <div class="card">
        <div class="card-header-row">
          <h3 class="card-title">Delivery Forecast &amp; Dependencies</h3>
          <div style="display:flex;gap:8px;flex-wrap:wrap;">
            <span class="badge badge-indigo">Overall Risk: ${esc(forecast.overall_risk_level || "Not assessed")}</span>
            <span class="badge badge-neutral">Confidence: ${esc(forecast.delivery_confidence || "Not assessed")}</span>
          </div>
        </div>
        <div class="two-col-grid">
          <div>
            <strong style="font-size:0.84rem;">Potential Challenges &amp; Delays</strong>
            ${
              forecast.schedule_threats?.length
                ? `<ul class="bullet-list" style="margin-top:6px;">${forecast.schedule_threats.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>`
                : `<p class="muted-text" style="margin-top:6px;">No delivery delays supported by current documents.</p>`
            }
          </div>
          <div>
            <strong style="font-size:0.84rem;">Important Dependencies &amp; Recommendations</strong>
            ${
              forecast.dependency_gaps?.length || forecast.key_recommendations?.length
                ? `<ul class="bullet-list" style="margin-top:6px;">${[
                    ...(forecast.dependency_gaps || []).map((g) => `Dependency Gap: ${g}`),
                    ...(forecast.key_recommendations || []),
                  ]
                    .map((x) => `<li>${esc(x)}</li>`)
                    .join("")}</ul>`
                : `<p class="muted-text" style="margin-top:6px;">None documented.</p>`
            }
          </div>
        </div>
      </div>
      <div class="card">
        <div class="card-header-row">
          <h3 class="card-title">Key Risk Findings (${risks.length})</h3>
          <button type="button" class="btn btn-outline btn-sm" id="insightsOpenRisksBtn">Open Full Risk Analysis &rarr;</button>
        </div>
        ${
          risks.length
            ? `<div class="stack-cards">${risks
                .slice(0, 4)
                .map((r) => {
                  const sev = (r.severity || "Medium").toLowerCase();
                  const cls = sev === "critical" || sev === "high" ? "badge-high" : sev === "medium" ? "badge-medium" : "badge-low";
                  return `
                  <div class="item-card">
                    <div class="item-card-header">
                      <span class="item-title">[${esc(r.risk_id)}] ${esc(r.title)}</span>
                      <span class="badge ${cls}">${esc(r.severity)}</span>
                    </div>
                    <p class="muted-text">${esc(r.description)}</p>
                  </div>`;
                })
                .join("")}</div>`
            : `<p class="muted-text">No risks identified in this project's documents.</p>`
        }
      </div>
    `;
    document.getElementById("insightsOpenRisksBtn")?.addEventListener("click", () => switchView("risksView"));

    const blockers = d.blockers?.blockers || [];
    const decisions = d.blockers?.pending_decisions || [];
    const actions = d.blockers?.action_items || [];
    blockerArea.innerHTML = `
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Identified Blockers (${blockers.length})</h3>
        ${
          blockers.length
            ? `<div class="stack-cards">${blockers
                .map(
                  (b) => `
                <div class="item-card">
                  <div class="item-card-header">
                    <span class="item-title">[${esc(b.blocker_id)}] ${esc(b.description)}</span>
                    <span class="badge badge-high">${esc(b.severity)}</span>
                  </div>
                  <p class="muted-text"><strong>Affected Area:</strong> ${esc(b.affected_area || "General")}</p>
                  <div class="mitigation-box"><strong>Recommended Action:</strong> ${esc(b.suggested_resolution || "Escalate to owner.")}</div>
                </div>`
                )
                .join("")}</div>`
            : `<p class="muted-text">No active blockers detected.</p>`
        }
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Pending Activities &amp; Open Decisions (${decisions.length})</h3>
        ${
          decisions.length
            ? `<ul class="bullet-list">${decisions
                .map(
                  (dec) =>
                    `<li><strong>[${esc(dec.decision_id)}]</strong> ${esc(dec.topic)} &mdash; <em>Owner: ${esc(dec.decision_maker || "Not specified")}</em></li>`
                )
                .join("")}</ul>`
            : `<p class="muted-text">No pending decisions documented.</p>`
        }
      </div>
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Action Items (${actions.length})</h3>
        ${
          actions.length
            ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>Action</th><th>Responsible Person</th><th>Due Date</th><th>Priority</th><th>Status</th></tr></thead><tbody>
              ${actions
                .map(
                  (a) => `<tr>
                    <td>${esc(a.task)}</td>
                    <td>${esc(a.assignee || "Not specified")}</td>
                    <td>${esc(a.deadline || "TBD")}</td>
                    <td><span class="badge ${a.priority === "High" ? "badge-high" : "badge-medium"}">${esc(a.priority || "Medium")}</span></td>
                    <td><span class="badge badge-indigo">${esc(a.status || "Open")}</span></td>
                  </tr>`
                )
                .join("")}
            </tbody></table></div>`
            : `<p class="muted-text">No action items extracted.</p>`
        }
      </div>
    `;
  }

  // ------------------------------------------------------------------ 4. Documentation + Document Library
  function renderDocumentLibrary() {
    const tbody = document.getElementById("docLibraryTableBody");
    if (!tbody) return;
    if (!state.activeProject) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">Select a project in Workspace to manage its documents.</td></tr>`;
      return;
    }

    const filtered = state.documents.filter((doc) => {
      const matchesType =
        state.docTypeFilter === "all" ||
        String(doc.file_type || "").toUpperCase() === state.docTypeFilter.toUpperCase();
      const matchesSearch =
        !state.docSearch || String(doc.filename || "").toLowerCase().includes(state.docSearch);
      return matchesType && matchesSearch;
    });

    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">${
        state.documents.length
          ? "No documents match the current search/filter."
          : `No documents uploaded yet for "${esc(state.activeProject.name)}".`
      }</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((doc) => {
        const isFailed = doc.status === "failed";
        const statusLabel = isFailed ? "Failed" : doc.verified ? "Indexed & Verified" : "Indexed";
        const statusCls = isFailed ? "badge-danger" : "badge-healthy";
        return `
        <tr>
          <td><strong>${esc(doc.filename)}</strong><br><span class="muted-text" style="font-size:0.75rem;">${formatBytes(doc.file_size || 0)} &bull; ${doc.chunks_count ?? 0} sections</span></td>
          <td><span class="badge badge-indigo">${esc(doc.file_type)}</span></td>
          <td><span class="badge badge-neutral">${esc(state.activeProject.name)}</span></td>
          <td>${formatDate(doc.uploaded_at)}</td>
          <td><span class="badge ${statusCls}">${statusLabel}</span></td>
          <td>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button type="button" class="btn btn-outline btn-sm" data-inspect-doc="${esc(doc.id)}">Details</button>
              <button type="button" class="btn btn-outline-danger btn-sm" data-del-doc="${esc(doc.id)}" data-del-name="${esc(doc.filename)}">Delete</button>
            </div>
          </td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll("[data-inspect-doc]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const doc = state.documents.find((d) => d.id === btn.dataset.inspectDoc);
        if (!doc) return;
        docDetailBody.innerHTML = `
          <div class="spec-row"><span>Filename</span><strong>${esc(doc.filename)}</strong></div>
          <div class="spec-row"><span>Project Association</span><strong>${esc(state.activeProject?.name || doc.project_id)}</strong></div>
          <div class="spec-row"><span>Project ID</span><strong><code>${esc(doc.project_id)}</code></strong></div>
          <div class="spec-row"><span>File Type / Size</span><strong>${esc(doc.file_type)} &bull; ${formatBytes(doc.file_size || 0)}</strong></div>
          <div class="spec-row"><span>Extracted Characters</span><strong>${doc.extracted_chars ?? 0}</strong></div>
          <div class="spec-row"><span>Processed Sections</span><strong>${doc.chunks_count ?? 0}</strong></div>
          <div class="spec-row"><span>Upload Date</span><strong>${formatDate(doc.uploaded_at)}</strong></div>
          <div class="spec-row"><span>Processing Status</span><strong>${
            doc.status === "failed"
              ? `Failed (${esc(doc.error_message || "Document could not be processed")})`
              : "Processed & Verified"
          }</strong></div>
        `;
        docDetailModal.classList.remove("hidden");
      });
    });

    bindDeleteDocButtons(tbody);
  }

  function renderDocumentation() {
    renderDocumentLibrary();

    const doc = state.documentation?.documentation;
    const storiesArea = document.getElementById("docStoriesArea");
    const riskArea = document.getElementById("docRiskArea");
    const actionsArea = document.getElementById("docActionsArea");

    if (!doc) {
      storiesArea.innerHTML = `<div class="card empty-card">User stories will appear here after running analysis or clicking <strong>Regenerate AI Docs</strong>.</div>`;
      riskArea.innerHTML = `<div class="card empty-card">Risk register entries will appear here after generation.</div>`;
      actionsArea.innerHTML = `<div class="card empty-card">Action items will appear here after generation.</div>`;
      return;
    }

    const stories = doc.user_stories || [];
    storiesArea.innerHTML = stories.length
      ? stories
          .map(
            (u) => `
          <div class="card">
            <div class="item-card-header">
              <div>
                <span class="badge badge-indigo">${esc(u.story_id)}</span>
                <span class="badge badge-neutral" style="margin-left:6px;">Role: ${esc(u.user_role)}</span>
              </div>
              <span class="badge ${u.priority === "High" ? "badge-high" : "badge-medium"}">${esc(u.priority)}</span>
            </div>
            <p style="font-weight:600;margin:8px 0;">${esc(u.user_story)}</p>
            ${
              u.acceptance_criteria?.length
                ? `<ul class="bullet-list">${u.acceptance_criteria.map((c) => `<li>${esc(c)}</li>`).join("")}</ul>`
                : ""
            }
            ${renderSourceChips(u.source_evidence)}
          </div>`
          )
          .join("")
      : `<div class="card empty-card">No user stories generated from the current documents.</div>`;

    const regs = doc.risk_register || [];
    riskArea.innerHTML = `
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Formal Risk Register (${regs.length})</h3>
        ${
          regs.length
            ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>ID</th><th>Description</th><th>Category</th><th>Prob / Impact</th><th>Severity</th><th>Mitigation Strategy</th><th>Responsible</th><th>Evidence</th></tr></thead><tbody>
              ${regs
                .map((r) => {
                  const sev = (r.severity || "Medium").toLowerCase();
                  const cls = sev === "critical" || sev === "high" ? "badge-high" : sev === "medium" ? "badge-medium" : "badge-low";
                  return `<tr>
                    <td><strong>${esc(r.risk_id)}</strong></td>
                    <td>${esc(r.risk_description)}</td>
                    <td>${esc(r.risk_category)}</td>
                    <td>${esc(r.probability)}${r.impact ? `<br><span class="muted-text">${esc(r.impact)}</span>` : ""}</td>
                    <td><span class="badge ${cls}">${esc(r.severity)}</span></td>
                    <td>${esc(r.mitigation_strategy || "-")}</td>
                    <td>${esc(r.responsible_person || "Not specified")}</td>
                    <td>${(r.source_evidence || []).map((s) => `<span class="source-chip">${esc(s)}</span>`).join(" ")}</td>
                  </tr>`;
                })
                .join("")}
            </tbody></table></div>`
            : `<p class="muted-text">No risk register entries available.</p>`
        }
      </div>`;

    const acts = doc.action_items || [];
    actionsArea.innerHTML = `
      <div class="card">
        <h3 class="card-title" style="margin-bottom:10px;">Generated Action Items (${acts.length})</h3>
        ${
          acts.length
            ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>ID</th><th>Action Description</th><th>Assigned Person</th><th>Priority</th><th>Due Date</th><th>Status</th><th>Related Blocker</th><th>Evidence</th></tr></thead><tbody>
              ${acts
                .map(
                  (a) => `<tr>
                    <td><strong>${esc(a.action_id)}</strong></td>
                    <td>${esc(a.action_description)}</td>
                    <td>${esc(a.assigned_person || "Not specified")}</td>
                    <td><span class="badge ${a.priority === "High" ? "badge-high" : "badge-medium"}">${esc(a.priority)}</span></td>
                    <td>${esc(a.due_date || "Not specified")}</td>
                    <td><span class="badge badge-indigo">${esc(a.status)}</span></td>
                    <td>${esc(a.related_blocker || "None")}</td>
                    <td>${(a.source_evidence || []).map((s) => `<span class="source-chip">${esc(s)}</span>`).join(" ")}</td>
                  </tr>`
                )
                .join("")}
            </tbody></table></div>`
            : `<p class="muted-text">No action items extracted.</p>`
        }
      </div>`;
  }

  // ------------------------------------------------------------------ 5. Project Health Renderer
  function renderHealth() {
    const area = document.getElementById("healthContentArea");
    const h = state.health?.health || state.analysis?.dossier?.health_report;
    if (!h) {
      area.innerHTML = `<div class="card empty-card">Health scoring has not been run for this project yet. Upload documents and run <strong>Analyze Project</strong> or <strong>Recalculate Health</strong>.</div>`;
      return;
    }

    const score = Number(h.overall_score ?? 0);
    const strokeColor = score >= 80 ? "#16a34a" : score >= 60 ? "#d97706" : "#dc2626";
    const badgeCls = score >= 80 ? "badge-healthy" : score >= 60 ? "badge-attention" : "badge-risk";
    const radius = 46;
    const circ = 2 * Math.PI * radius;
    const offset = circ - (Math.max(0, Math.min(100, score)) / 100) * circ;
    const dims = h.dimensions || [];

    area.innerHTML = `
      <div class="card health-hero">
        <div style="display:flex;align-items:center;gap:22px;flex-wrap:wrap;">
          <div class="health-gauge-wrap" aria-label="Health score ${score} out of 100">
            <svg width="116" height="116" viewBox="0 0 116 116">
              <circle cx="58" cy="58" r="${radius}" fill="none" stroke="var(--border)" stroke-width="10"></circle>
              <circle cx="58" cy="58" r="${radius}" fill="none" stroke="${strokeColor}" stroke-width="10"
                stroke-linecap="round" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"></circle>
            </svg>
            <div class="health-gauge-label">
              <span class="health-score-num">${score}</span>
              <span class="health-score-max">/ 100</span>
            </div>
          </div>
          <div>
            <span class="badge ${badgeCls}" style="margin-bottom:6px;">${esc(h.status)}</span>
            <h2 class="card-title">Overall Project Health &mdash; ${esc(state.activeProject?.name || "")}</h2>
            <p class="muted-text" style="max-width:620px;margin-top:4px;">${esc(h.summary_explanation)}</p>
          </div>
        </div>
      </div>

      ${
        dims.length
          ? `<div class="card">
              <h3 class="card-title" style="margin-bottom:12px;">Dimension Score Comparison</h3>
              <div class="stack-cards" style="gap:10px;">
                ${dims
                  .map((dim) => {
                    const dCls = dim.score >= 80 ? "healthy" : dim.score >= 60 ? "attention" : "risk";
                    return `
                    <div class="chart-row-bar">
                      <span><strong>${esc(dim.name)}</strong></span>
                      <div class="dim-bar-track" style="margin:0;"><div class="dim-bar-fill ${dCls}" style="width:${dim.score}%;"></div></div>
                      <span style="text-align:right;font-weight:700;">${dim.score}%</span>
                    </div>`;
                  })
                  .join("")}
              </div>
            </div>`
          : ""
      }

      <div class="dim-grid">
        ${dims
          .map((dim) => {
            const dCls = dim.score >= 80 ? "healthy" : dim.score >= 60 ? "attention" : "risk";
            const dBadge = dim.score >= 80 ? "badge-healthy" : dim.score >= 60 ? "badge-attention" : "badge-risk";
            return `
            <div class="card">
              <div class="item-card-header">
                <h3 class="card-title">${esc(dim.name)}</h3>
                <span class="badge ${dBadge}">${dim.score}/100 &bull; ${esc(dim.status)}</span>
              </div>
              <div class="dim-bar-track"><div class="dim-bar-fill ${dCls}" style="width:${dim.score}%;"></div></div>
              <p class="muted-text">${esc(dim.explanation)}</p>
              ${
                dim.evidence?.length
                  ? `<ul class="bullet-list" style="margin-top:8px;">${dim.evidence.map((e) => `<li>${esc(e)}</li>`).join("")}</ul>`
                  : ""
              }
              ${
                dim.recommendations?.length
                  ? `<div class="mitigation-box"><strong>Recommendation:</strong> ${esc(dim.recommendations[0])}</div>`
                  : ""
              }
            </div>`;
          })
          .join("")}
      </div>

      <div class="two-col-grid">
        <div class="card">
          <h3 class="card-title" style="margin-bottom:8px;">Areas Requiring Attention</h3>
          ${
            h.major_risks?.length || h.major_blockers?.length
              ? `<ul class="bullet-list">${[...(h.major_risks || []), ...(h.major_blockers || [])]
                  .map((x) => `<li>${esc(x)}</li>`)
                  .join("")}</ul>`
              : `<p class="muted-text">No critical or high-severity risks/blockers flagged.</p>`
          }
        </div>
        <div class="card">
          <h3 class="card-title" style="margin-bottom:8px;">Recommended Actions</h3>
          ${
            h.recommendations?.length
              ? `<ul class="bullet-list">${h.recommendations.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>`
              : `<p class="muted-text">No urgent remediation actions required.</p>`
          }
        </div>
      </div>
    `;
  }

  // ------------------------------------------------------------------ 6. Dedicated Risk Analysis Renderer
  function renderRisksView() {
    const area = document.getElementById("riskAnalysisContentArea");
    if (!area) return;

    const d = state.analysis?.dossier;
    if (!d) {
      area.innerHTML = `<div class="card empty-card">Risk analysis has not been executed for this project yet. Click <strong>Refresh Risk Analysis</strong> or run <strong>Analyze Project</strong> from Workspace.</div>`;
      return;
    }

    const risks = d.risks?.risks || [];
    const forecast = d.risks?.delivery_forecast || {};
    const projectName = state.activeProject?.name || "Active Project";

    const classifyTier = (sev) => {
      const s = String(sev || "Medium").toLowerCase();
      if (s === "critical" || s === "high") return "high";
      if (s === "low") return "low";
      return "medium";
    };

    const counts = { high: 0, medium: 0, low: 0 };
    risks.forEach((r) => {
      counts[classifyTier(r.severity)] += 1;
    });
    const total = risks.length;

    // Build SVG Donut arcs from genuine counts
    const radius = 42;
    const circ = 2 * Math.PI * radius;
    const segments = [
      { key: "high", count: counts.high, color: "#dc2626", label: "High / Critical" },
      { key: "medium", count: counts.medium, color: "#d97706", label: "Medium" },
      { key: "low", count: counts.low, color: "#16a34a", label: "Low" },
    ];
    let cumulative = 0;
    const donutArcs =
      total > 0
        ? segments
            .map((seg) => {
              if (!seg.count) return "";
              const segLen = (seg.count / total) * circ;
              const arc = `<circle cx="56" cy="56" r="${radius}" fill="none" stroke="${seg.color}" stroke-width="14"
                stroke-dasharray="${segLen.toFixed(1)} ${(circ - segLen).toFixed(1)}"
                stroke-dashoffset="${(-cumulative).toFixed(1)}"></circle>`;
              cumulative += segLen;
              return arc;
            })
            .join("")
        : `<circle cx="56" cy="56" r="${radius}" fill="none" stroke="var(--border)" stroke-width="14"></circle>`;

    const visibleRisks =
      state.riskFilter === "all"
        ? risks
        : risks.filter((r) => classifyTier(r.severity) === state.riskFilter);

    const groups = [
      { tier: "high", title: "High Risk", badge: "badge-high" },
      { tier: "medium", title: "Medium Risk", badge: "badge-medium" },
      { tier: "low", title: "Low Risk", badge: "badge-low" },
    ].filter((g) => state.riskFilter === "all" || state.riskFilter === g.tier);

    area.innerHTML = `
      <div class="risk-summary-grid">
        <div class="card">
          <h3 class="card-title" style="margin-bottom:12px;">Severity Distribution</h3>
          <div class="risk-donut-box">
            <svg width="112" height="112" viewBox="0 0 112 112" style="transform:rotate(-90deg);">
              ${donutArcs}
            </svg>
            <div class="risk-legend">
              ${segments
                .map(
                  (s) => `<div class="legend-item"><span class="legend-dot" style="background:${s.color};"></span><span>${s.label}: <strong>${s.count}</strong></span></div>`
                )
                .join("")}
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-header-row">
            <h3 class="card-title">Delivery Forecast Overview</h3>
            <span class="badge badge-indigo">${esc(projectName)}</span>
          </div>
          <div class="summary-stats-row" style="margin-bottom:10px;">
            <div class="stat-box"><span class="stat-label">Total Risks</span><span class="stat-value">${total}</span></div>
            <div class="stat-box"><span class="stat-label">Risk Level</span><span class="stat-value" style="font-size:1.15rem;">${esc(forecast.overall_risk_level || "Not assessed")}</span></div>
            <div class="stat-box"><span class="stat-label">Confidence</span><span class="stat-value" style="font-size:1.15rem;">${esc(forecast.delivery_confidence || "Not assessed")}</span></div>
          </div>
          ${
            forecast.schedule_threats?.length
              ? `<p class="muted-text"><strong>Top Schedule Threat:</strong> ${esc(forecast.schedule_threats[0])}</p>`
              : `<p class="muted-text">No explicit schedule delays reported in uploaded documents.</p>`
          }
        </div>
      </div>

      ${
        !visibleRisks.length
          ? `<div class="card empty-card">No ${state.riskFilter === "all" ? "" : state.riskFilter + " "}risks found for ${esc(projectName)}.</div>`
          : groups
              .map((grp) => {
                const items = visibleRisks.filter((r) => classifyTier(r.severity) === grp.tier);
                if (!items.length) return "";
                return `
                <div class="card">
                  <div class="card-header-row">
                    <h3 class="card-title">${grp.title} (${items.length})</h3>
                    <span class="badge ${grp.badge}">${grp.title}</span>
                  </div>
                  <div class="stack-cards">
                    ${items
                      .map(
                        (r) => `
                      <div class="item-card">
                        <div class="item-card-header">
                          <span class="item-title">[${esc(r.risk_id)}] ${esc(r.title)}</span>
                          <div style="display:flex;gap:6px;flex-wrap:wrap;">
                            ${r.category ? `<span class="badge badge-neutral">${esc(r.category)}</span>` : ""}
                            ${r.probability ? `<span class="badge badge-indigo">Prob: ${esc(r.probability)}</span>` : ""}
                            <span class="badge ${grp.badge}">${esc(r.severity)}</span>
                          </div>
                        </div>
                        <p class="muted-text">${esc(r.description)}</p>
                        ${r.impact ? `<p class="muted-text" style="margin-top:6px;"><strong>Potential Impact:</strong> ${esc(r.impact)}</p>` : ""}
                        <div class="mitigation-box"><strong>Recommended Mitigation:</strong> ${esc(r.mitigation_plan || "Monitor closely.")}</div>
                      </div>`
                      )
                      .join("")}
                  </div>
                </div>`;
              })
              .join("")
      }
    `;
  }

  // ------------------------------------------------------------------ 7. Settings Renderer
  function renderSettings(statusData) {
    const statusEl = document.getElementById("setBackendStatus");
    if (!statusEl) return;
    if (!statusData) {
      statusEl.textContent = "Offline / Unreachable";
      document.getElementById("setLlmProvider").textContent = "-";
      document.getElementById("setLlmModel").textContent = "-";
      return;
    }
    statusEl.textContent = statusData.status ? statusData.status.toUpperCase() : "HEALTHY";
    document.getElementById("setLlmProvider").textContent = statusData.llm_provider || "mock";
    document.getElementById("setLlmModel").textContent = statusData.llm_model || "default";
  }

  // ------------------------------------------------------------------ Assistant & Shared Utilities
  function renderAssistantHeaderAndChat() {
    const pName = state.activeProject ? state.activeProject.name : "No project selected";
    assistantProjectName.textContent = pName;
    assistantWelcomeProject.textContent = pName;
    renderAssistantMessages();
  }

  function formatInlineMd(escapedLine) {
    return escapedLine.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  }

  function formatAssistantContent(rawText) {
    const lines = String(rawText || "").split(/\r?\n/);
    const out = [];
    let inList = false;

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (!trimmed) {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        continue;
      }
      if (/^#{1,4}\s+/.test(trimmed)) {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        const headingText = trimmed.replace(/^#{1,4}\s+/, "");
        out.push(`<h4>${formatInlineMd(esc(headingText))}</h4>`);
      } else if (/^[-*•]\s+/.test(trimmed)) {
        if (!inList) {
          out.push("<ul>");
          inList = true;
        }
        const itemText = trimmed.replace(/^[-*•]\s+/, "");
        out.push(`<li>${formatInlineMd(esc(itemText))}</li>`);
      } else {
        if (inList) {
          out.push("</ul>");
          inList = false;
        }
        out.push(`<p>${formatInlineMd(esc(trimmed))}</p>`);
      }
    }
    if (inList) out.push("</ul>");
    return `<div class="chat-formatted">${out.join("")}</div>`;
  }

  function renderAssistantMessages() {
    if (!state.chatMessages.length) {
      assistantMessages.innerHTML = `<div class="muted-text" style="margin:auto;text-align:center;">Ask a question or click a prompt above to query <strong>${esc(state.activeProject?.name || "this project")}</strong>.</div>`;
      return;
    }
    assistantMessages.innerHTML = state.chatMessages
      .map((m) => {
        if (m.role === "user") {
          return `<div class="chat-bubble user">${esc(m.content)}</div>`;
        }
        const srcs = renderSourceChips(m.sources);
        const errCls = m.isError ? " error-msg" : "";
        return `<div class="chat-bubble assistant${errCls}">${formatAssistantContent(m.content)}${srcs}</div>`;
      })
      .join("");
    assistantMessages.scrollTop = assistantMessages.scrollHeight;
  }

  function renderSourceChips(sources) {
    if (!sources || !sources.length) return "";
    return `<div class="source-chips">${sources.map((s) => `<span class="source-chip">${esc(s)}</span>`).join("")}</div>`;
  }

  function downloadBlob(content, filename, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  function switchView(viewId) {
    document.querySelectorAll(".nav-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === viewId);
    });
    document.querySelectorAll(".view").forEach((v) => {
      v.classList.toggle("active", v.id === viewId);
    });
    const meta = VIEW_META[viewId];
    if (meta) {
      if (topHeaderTitle) topHeaderTitle.textContent = meta.title;
      if (topHeaderDesc) topHeaderDesc.textContent = meta.desc;
    }
    closeMobileSidebar();
  }

  function showUploadFeedback(type, msg) {
    uploadFeedback.className = `alert ${type}`;
    uploadFeedback.textContent = msg;
    uploadFeedback.classList.remove("hidden");
  }

  function showToast(msg, isError = false) {
    globalToast.textContent = msg;
    globalToast.className = `toast ${isError ? "error" : ""}`;
    globalToast.classList.remove("hidden");
    setTimeout(() => globalToast.classList.add("hidden"), 3800);
  }

  function setUploading(loading) {
    uploadAllBtn.disabled = loading;
    document.getElementById("uploadAllText").textContent = loading
      ? "Processing & Verifying..."
      : "Upload & Process Documents";
    document.getElementById("uploadAllSpinner").classList.toggle("hidden", !loading);
  }

  function setAnalyzing(loading) {
    [analyzeProjectBtn, qaAnalyzeBtn, refreshInsightsBtn, reanalyzeRisksBtn].forEach((b) => {
      if (b) b.disabled = loading;
    });
    document.getElementById("analyzeBtnText").textContent = loading ? "Analyzing..." : "Analyze Project";
    document.getElementById("analyzeSpinner").classList.toggle("hidden", !loading);
    const qaTitle = document.getElementById("qaAnalyzeTitle");
    if (qaTitle) qaTitle.textContent = loading ? "Analyzing Project..." : "Analyze Project";
    const riText = document.getElementById("refreshInsightsText");
    if (riText) riText.textContent = loading ? "Analyzing..." : "Analyze / Refresh Insights";
    document.getElementById("refreshInsightsSpinner")?.classList.toggle("hidden", !loading);
    const rrText = document.getElementById("reanalyzeRisksText");
    if (rrText) rrText.textContent = loading ? "Analyzing..." : "Refresh Risk Analysis";
    document.getElementById("reanalyzeRisksSpinner")?.classList.toggle("hidden", !loading);
  }

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 B";
    const k = 1024;
    const u = ["B", "KB", "MB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return `${parseFloat((bytes / Math.pow(k, i)).toFixed(1))} ${u[i]}`;
  }

  function formatDate(iso) {
    if (!iso) return "--";
    const dt = new Date(iso);
    return Number.isNaN(dt.getTime()) ? iso : dt.toLocaleDateString();
  }

  fetchSystemStatus();
  loadProjects();
});
