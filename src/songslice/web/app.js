const form = document.querySelector("#upload-form");
const fileInput = document.querySelector("#audio-file");
const minSectionInput = document.querySelector("#min-section-seconds");
const maxSectionsInput = document.querySelector("#max-sections");
const button = document.querySelector("#analyze-button");
const statusEl = document.querySelector("#status");
const summaryEl = document.querySelector("#summary");
const timelineEl = document.querySelector("#timeline");
const downloadsEl = document.querySelector("#downloads");

function formatSeconds(seconds) {
  const rounded = Math.round(seconds);
  const minutes = Math.floor(rounded / 60);
  const rest = String(rounded % 60).padStart(2, "0");
  return `${minutes}m${rest}s`;
}

function renderJob(job) {
  if (job.status === "error") {
    statusEl.textContent = "Analysis failed";
    summaryEl.textContent = job.error || "The audio file could not be analyzed.";
    timelineEl.innerHTML = "";
    downloadsEl.innerHTML = "";
    return;
  }

  const timeline = job.timeline;
  statusEl.textContent = "Complete";
  summaryEl.textContent = `Structure: ${timeline.structure} · Confidence: ${timeline.overall_confidence.toFixed(2)}`;
  timelineEl.innerHTML = "";
  timeline.sections.forEach((section) => {
    const item = document.createElement("li");
    item.innerHTML = `
      <span class="badge">${section.label}</span>
      <span>${formatSeconds(section.start_seconds)} to ${formatSeconds(section.end_seconds)}</span>
      <span>${Math.round(section.group_confidence * 100)}%</span>
    `;
    timelineEl.appendChild(item);
  });

  downloadsEl.innerHTML = "";
  job.files.forEach((filename) => {
    const link = document.createElement("a");
    link.href = `/api/jobs/${job.id}/files/${encodeURIComponent(filename)}`;
    link.textContent = filename;
    downloadsEl.appendChild(link);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    return;
  }

  const data = new FormData();
  data.append("file", file);
  data.append("min_section_seconds", minSectionInput.value);
  data.append("max_sections", maxSectionsInput.value);

  button.disabled = true;
  statusEl.textContent = "Analyzing";
  summaryEl.textContent = "";
  timelineEl.innerHTML = "";
  downloadsEl.innerHTML = "";

  try {
    const response = await fetch("/api/jobs", { method: "POST", body: data });
    const job = await response.json();
    renderJob(job);
  } catch (error) {
    statusEl.textContent = "Analysis failed";
    summaryEl.textContent = error instanceof Error ? error.message : "Network error";
  } finally {
    button.disabled = false;
  }
});
