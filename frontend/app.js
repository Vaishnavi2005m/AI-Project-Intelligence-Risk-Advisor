/**
 * AI Project Intelligence & Risk Advisor
 * Milestone 1 (Ingestion + RAG) & Milestone 2 (Multi-Agent Analysis) UI Controller
 */

document.addEventListener("DOMContentLoaded", () => {
  const API_BASE = window.location.origin.startsWith("http")
    ? window.location.origin
    : "http://localhost:8000";

  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const selectedFileInfo = document.getElementById("selectedFileInfo");
  const selectedFileName = document.getElementById("selectedFileName");
  const selectedFileSize = document.getElementById("selectedFileSize");
  const fileExtTag = document.getElementById("fileExtTag");
  const clearFileBtn = document.getElementById("clearFileBtn");
  const uploadBtn = document.getElementById("uploadBtn");
  const uploadBtnText = document.getElementById("uploadBtnText");
  const uploadSpinner = document.getElementById("uploadSpinner");
  const uploadAlert = document.getElementById("uploadAlert");
  const alertTitle = document.getElementById("alertTitle");
  const alertMessage = document.getElementById("alertMessage");
  const alertIcon = document.getElementById("alertIcon");

  const analyzeBtn = document.getElementById("analyzeBtn");
  const analyzeBtnText = document.getElementById("analyzeBtnText");
  const analyzeSpinner = document.getElementById("analyzeSpinner");
  const analyzeAlert = document.getElementById("analyzeAlert");
  const analyzeErrorMessage = document.getElementById("analyzeErrorMessage");
  const systemStatusText = document.getElementById("systemStatusText");

  const summaryBanner = document.getElementById("summaryBanner");
  const statChunks = document.getElementById("statChunks");
  const statRisks = document.getElementById("statRisks");
  const statBlockers = document.getElementById("statBlockers");
  const statConfidence = document.getElementById("statConfidence");

  const scopeContent = document.getElementById("scopeContent");
  const riskContent = document.getElementById("riskContent");
  const blockerContent = document.getElementById("blockerContent");
  const sourcesFooter = document.getElementById("sourcesFooter");
  const sourcesList = document.getElementById("sourcesList");

  let currentFile = null;

  fetchSystemStatus();

  async function fetchSystemStatus() {
    try {
      const res = await fetch(`${API_BASE}/api/status`);
      if (!res.ok) throw new Error("Status unavailable");
      const data = await res.json();
      const provider = (data.llm_provider || "mock").toUpperCase();
      const model = data.llm_model ? ` (${data.llm_model})` : "";
      const chunks = data.total_indexed_chunks || 0;
      systemStatusText.textContent = `System Active • ChromaDB: ${chunks} Chunks • LLM: ${provider}${model}`;
      statChunks.textContent = chunks;
    } catch {
      systemStatusText.textContent = "Backend Offline — Start with: python main.py";
    }
  }

  dropZone.addEventListener("click", () => fileInput.click());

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
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFile(e.dataTransfer.files[0]);
    }
  });

  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files.length > 0) {
      handleFile(e.target.files[0]);
    }
  });

  clearFileBtn.addEventListener("click", () => {
    currentFile = null;
    fileInput.value = "";
    selectedFileInfo.classList.add("hidden");
    uploadBtn.disabled = true;
    hideAlert();
  });

  function handleFile(file) {
    hideAlert();
    const ext = "." + file.name.split(".").pop().toLowerCase();
    const allowed = [".pdf", ".docx", ".csv", ".txt"];

    if (!allowed.includes(ext)) {
      showAlert("error", "Unsupported Format", "Please select a PDF, DOCX, CSV, or TXT file.");
      return;
    }

    if (file.size > 25 * 1024 * 1024) {
      showAlert("error", "File Too Large", "Maximum supported file size is 25MB.");
      return;
    }

    currentFile = file;
    selectedFileName.textContent = file.name;
    selectedFileSize.textContent = formatBytes(file.size);
    fileExtTag.textContent = ext.replace(".", "").toUpperCase();

    selectedFileInfo.classList.remove("hidden");
    uploadBtn.disabled = false;
  }

  uploadBtn.addEventListener("click", async () => {
    if (!currentFile) return;

    setUploading(true);
    hideAlert();

    const formData = new FormData();
    formData.append("file", currentFile);
    formData.append("project_id", "default");

    try {
      const res = await fetch(`${API_BASE}/api/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      if (res.ok) {
        showAlert(
          "success",
          "Document Ingested Successfully",
          `"${currentFile.name}" chunked and indexed into ChromaDB (${data.extracted_chars} chars, ${data.chunks_created} chunks).`
        );
        await fetchSystemStatus();
      } else {
        showAlert("error", "Upload Failed", data.detail || "Server error while processing document.");
      }
    } catch {
      showAlert(
        "error",
        "Connection Error",
        `Could not reach backend API server at ${API_BASE}. Make sure "python main.py" is running.`
      );
    } finally {
      setUploading(false);
    }
  });

  analyzeBtn.addEventListener("click", async () => {
    setAnalyzing(true);
    analyzeAlert.classList.add("hidden");

    try {
      const res = await fetch(`${API_BASE}/api/analyze?project_id=default`, {
        method: "POST",
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Analysis request failed.");
      }

      const dossier = await res.json();
      renderDossier(dossier);
    } catch (err) {
      analyzeErrorMessage.textContent = err.message;
      analyzeAlert.classList.remove("hidden");
    } finally {
      setAnalyzing(false);
    }
  });

  function renderDossier(d) {
    summaryBanner.classList.remove("hidden");

    const risksCount = d.risks && d.risks.risks ? d.risks.risks.length : 0;
    const blockersCount = d.blockers && d.blockers.blockers ? d.blockers.blockers.length : 0;
    const confidence =
      d.risks && d.risks.delivery_forecast
        ? d.risks.delivery_forecast.delivery_confidence
        : "Medium";

    statRisks.textContent = risksCount;
    statBlockers.textContent = blockersCount;
    statConfidence.textContent = String(confidence || "Medium").toUpperCase();

    // 1. Scope & Deliverables
    const scope = d.scope || {};
    let scopeHtml = `
      <div style="margin-bottom: 16px;">
        <h3 style="font-size: 1.05rem; color: #1e3a8a;">${esc(scope.project_name || "Project Assessment")}</h3>
        <p style="color: #475569; font-size: 0.9rem; margin-top: 4px;"><strong>Goal:</strong> ${esc(scope.project_goal || "Not specified")}</p>
      </div>
    `;

    if (scope.in_scope && scope.in_scope.length > 0) {
      scopeHtml += `
        <div style="margin-bottom: 14px;">
          <strong class="section-label">In Scope:</strong>
          <ul style="padding-left: 20px; font-size: 0.85rem; color: #334155; margin-top: 4px;">
            ${scope.in_scope.map((s) => `<li>${esc(s)}</li>`).join("")}
          </ul>
        </div>
      `;
    }

    if (scope.out_of_scope && scope.out_of_scope.length > 0) {
      scopeHtml += `
        <div style="margin-bottom: 14px;">
          <strong class="section-label">Out of Scope:</strong>
          <ul style="padding-left: 20px; font-size: 0.85rem; color: #64748b; margin-top: 4px;">
            ${scope.out_of_scope.map((s) => `<li>${esc(s)}</li>`).join("")}
          </ul>
        </div>
      `;
    }

    if (scope.deliverables && scope.deliverables.length > 0) {
      scopeHtml += `<strong style="font-size: 0.85rem; color: #0f172a; text-transform: uppercase;">Deliverables:</strong>`;
      scopeHtml += scope.deliverables
        .map(
          (item) => `
          <div class="item-card" style="margin-top: 6px;">
            <div class="item-title-row">
              <span class="item-title">${esc(item.title)}</span>
              <span class="badge-risk badge-low">${esc(item.status || "Planned")}</span>
            </div>
            <p class="item-desc">${esc(item.description || "")}</p>
            <div class="item-meta">
              Owner: <strong>${esc(item.owner || "Unassigned")}</strong> &bull; Due: <strong>${esc(item.due_date || "TBD")}</strong>
            </div>
          </div>
        `
        )
        .join("");
    }

    if (scope.milestones && scope.milestones.length > 0) {
      scopeHtml += `<strong style="font-size: 0.85rem; color: #0f172a; text-transform: uppercase; margin-top: 14px; display: block;">Milestones:</strong>`;
      scopeHtml += scope.milestones
        .map(
          (m) => `
          <div class="item-card" style="margin-top: 6px;">
            <div class="item-title-row">
              <span class="item-title">${esc(m.name)}</span>
              <span class="badge-risk badge-low">${esc(m.status || "Pending")}</span>
            </div>
            <div class="item-meta">Target: <strong>${esc(m.target_date || "TBD")}</strong></div>
          </div>
        `
        )
        .join("");
    }

    const roles = scope.roles_and_responsibilities || {};
    const roleEntries = Object.entries(roles);
    if (roleEntries.length > 0) {
      scopeHtml += `<strong style="font-size: 0.85rem; color: #0f172a; text-transform: uppercase; margin-top: 14px; display: block;">Roles &amp; Responsibilities:</strong>`;
      scopeHtml += `<ul style="padding-left: 20px; font-size: 0.85rem; color: #334155; margin-top: 4px;">
        ${roleEntries.map(([r, desc]) => `<li><strong>${esc(r)}:</strong> ${esc(desc)}</li>`).join("")}
      </ul>`;
    }

    scopeContent.innerHTML = scopeHtml;

    // 2. Risks & Delivery Forecast
    const risks = d.risks || {};
    const riskList = risks.risks || [];
    const forecast = risks.delivery_forecast || {};
    let riskHtml = `
      <div class="item-card" style="background: #f8fafc; margin-bottom: 14px;">
        <div class="item-title-row">
          <span class="item-title">Delivery Forecast Summary</span>
          <span class="badge-risk badge-medium">Overall Risk: ${esc(forecast.overall_risk_level || "Moderate")}</span>
        </div>
        ${
          forecast.schedule_threats && forecast.schedule_threats.length > 0
            ? `<p class="item-desc"><strong>Schedule Threats:</strong> ${forecast.schedule_threats.map(esc).join("; ")}</p>`
            : ""
        }
        ${
          forecast.dependency_gaps && forecast.dependency_gaps.length > 0
            ? `<p class="item-desc"><strong>Dependency Gaps:</strong> ${forecast.dependency_gaps.map(esc).join("; ")}</p>`
            : ""
        }
        ${
          forecast.key_recommendations && forecast.key_recommendations.length > 0
            ? `<p class="item-desc" style="margin-bottom: 0;"><strong>Recommendations:</strong> ${forecast.key_recommendations.map(esc).join("; ")}</p>`
            : ""
        }
      </div>
    `;

    if (riskList.length === 0) {
      riskHtml += `<p class="placeholder-text">No high-priority risks detected in the uploaded documents.</p>`;
    } else {
      riskHtml += riskList
        .map((r) => {
          const sev = (r.severity || "").toLowerCase();
          const sevClass =
            sev === "high" || sev === "critical"
              ? "badge-high"
              : sev === "medium"
              ? "badge-medium"
              : "badge-low";

          return `
            <div class="item-card">
              <div class="item-title-row">
                <span class="item-title">[${esc(r.risk_id)}] ${esc(r.title)}</span>
                <span class="badge-risk ${sevClass}">${esc(r.severity)}</span>
              </div>
              <p class="item-desc">${esc(r.description)}</p>
              <div style="background: #f8fafc; border-left: 3px solid #3b82f6; padding: 6px 10px; border-radius: 4px; font-size: 0.85rem; margin-top: 6px;">
                <strong>Mitigation:</strong> ${esc(r.mitigation_plan || "Establish monitoring.")}
              </div>
            </div>
          `;
        })
        .join("");
    }
    riskContent.innerHTML = riskHtml;

    // 3. Blockers, Pending Decisions & Action Items
    const blockers = d.blockers || {};
    const blkList = blockers.blockers || [];
    const decisions = blockers.pending_decisions || [];
    const actions = blockers.action_items || [];
    let blkHtml = "";

    if (blkList.length === 0 && decisions.length === 0 && actions.length === 0) {
      blkHtml = `<p class="placeholder-text">No active blockers, pending decisions, or action items found.</p>`;
    } else {
      if (blkList.length > 0) {
        blkHtml += `<strong style="font-size: 0.85rem; color: #0f172a; text-transform: uppercase;">Active Blockers:</strong>`;
        blkHtml += blkList
          .map(
            (b) => `
            <div class="item-card" style="border-left: 3px solid #dc2626; margin-top: 6px;">
              <div class="item-title-row">
                <span class="item-title">[${esc(b.blocker_id)}] ${esc(b.description)}</span>
                <span class="badge-risk badge-high">${esc(b.severity)}</span>
              </div>
              <div class="item-meta">
                Affected: <strong>${esc(b.affected_area)}</strong> &bull; Resolution: ${esc(b.suggested_resolution)}
              </div>
            </div>
          `
          )
          .join("");
      }

      if (decisions.length > 0) {
        blkHtml += `<strong style="font-size: 0.85rem; color: #0f172a; text-transform: uppercase; margin-top: 14px; display: block;">Pending Decisions:</strong>`;
        blkHtml += decisions
          .map(
            (dec) => `
            <div class="item-card" style="margin-top: 6px;">
              <div class="item-title-row">
                <span class="item-title">[${esc(dec.decision_id)}] ${esc(dec.topic)}</span>
                <span class="badge-risk badge-medium">${esc(dec.urgency || "Medium")}</span>
              </div>
              <div class="item-meta">
                Decision Maker: <strong>${esc(dec.decision_maker || "Unassigned")}</strong>
              </div>
            </div>
          `
          )
          .join("");
      }

      if (actions.length > 0) {
        blkHtml += `<strong style="font-size: 0.85rem; color: #0f172a; text-transform: uppercase; margin-top: 14px; display: block;">Action Items:</strong>`;
        blkHtml += actions
          .map(
            (a) => `
            <div class="item-card" style="margin-top: 6px;">
              <div class="item-title-row">
                <span class="item-title">${esc(a.task)}</span>
                <span class="badge-risk badge-medium">${esc(a.status || "Open")}</span>
              </div>
              <div class="item-meta">
                Assignee: <strong>${esc(a.assignee || "Unassigned")}</strong> &bull; Deadline: <strong>${esc(a.deadline || "TBD")}</strong>
              </div>
            </div>
          `
          )
          .join("");
      }
    }
    blockerContent.innerHTML = blkHtml;

    // 4. Grounded Sources Footer
    const refs = d.all_sources_referenced || [];
    if (refs.length > 0) {
      sourcesList.textContent = refs.join(" | ");
      sourcesFooter.classList.remove("hidden");
    } else {
      sourcesFooter.classList.add("hidden");
    }
  }

  document.querySelectorAll(".tab").forEach((tabBtn) => {
    tabBtn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-content").forEach((tc) => tc.classList.remove("active"));

      tabBtn.classList.add("active");
      const targetId = tabBtn.getAttribute("data-tab");
      const targetContent = document.getElementById(targetId);
      if (targetContent) targetContent.classList.add("active");
    });
  });

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showAlert(type, title, msg) {
    uploadAlert.className = `alert ${type}`;
    alertTitle.textContent = title;
    alertMessage.textContent = msg;
    alertIcon.textContent = type === "success" ? "✓" : "!";
    uploadAlert.classList.remove("hidden");
  }

  function hideAlert() {
    uploadAlert.classList.add("hidden");
  }

  function setUploading(loading) {
    uploadBtn.disabled = loading;
    uploadBtnText.textContent = loading ? "Ingesting Document..." : "Upload & Ingest into Knowledge Base";
    uploadSpinner.classList.toggle("hidden", !loading);
  }

  function setAnalyzing(loading) {
    analyzeBtn.disabled = loading;
    analyzeBtnText.textContent = loading ? "Analyzing..." : "Run Multi-Agent Analysis";
    analyzeSpinner.classList.toggle("hidden", !loading);
  }

  function formatBytes(bytes) {
    if (bytes === 0) return "0 Bytes";
    const k = 1024;
    const sizes = ["Bytes", "KB", "MB"];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
  }
});
