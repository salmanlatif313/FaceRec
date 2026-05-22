const statusEl = document.getElementById("streamStatus");
const videoEl = document.getElementById("video");
const facesEl = document.getElementById("faces");
const recentFacesEl = document.getElementById("recentFaces");
const enrollForm = document.getElementById("enrollForm");
const enrollResult = document.getElementById("enrollResult");
const photoEnrollForm = document.getElementById("photoEnrollForm");
const photoEnrollResult = document.getElementById("photoEnrollResult");
const peopleList = document.getElementById("peopleList");
const entriesList = document.getElementById("entriesList");
const entrySearch = document.getElementById("entrySearch");
const entryDay = document.getElementById("entryDay");
const entryScope = document.getElementById("entryScope");

const captureToggleBtn = document.getElementById("captureToggle");

const entryFilters = {
  search: "",
  day: "",
  scope: "all",
};

function setText(id, value) {
  document.getElementById(id).textContent = value || "-";
}

function renderFaces(faces, knownFaces) {
  facesEl.innerHTML = "";
  const visible = faces && faces.length ? faces.map((f) => `${f.name} ${f.score}`) : knownFaces || [];
  if (!visible.length) {
    facesEl.textContent = "No enrolled faces";
    return;
  }
  visible.forEach((name) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = name;
    facesEl.appendChild(chip);
  });
}

function renderRecentFaces(recentFaces) {
  recentFacesEl.innerHTML = "";
  if (!recentFaces || !recentFaces.length) {
    const item = document.createElement("li");
    item.className = "empty";
    item.textContent = "No faces detected yet";
    recentFacesEl.appendChild(item);
    return;
  }

  recentFaces.slice(0, 10).forEach((face) => {
    const item = document.createElement("li");
    const name = document.createElement("span");
    const timestamp = document.createElement("time");
    name.textContent = `${face.name} ${face.score}`;
    timestamp.textContent = face.timestamp;
    item.append(name, timestamp);
    recentFacesEl.appendChild(item);
  });
}

function renderPeople(people) {
  peopleList.innerHTML = "";
  if (!people || !people.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No people enrolled yet";
    peopleList.appendChild(empty);
    return;
  }

  people.forEach((person) => {
    const item = document.createElement("article");
    item.className = "person-card";

    const photo = document.createElement("div");
    photo.className = "person-photo";
    if (person.profile_photo_url) {
      const img = document.createElement("img");
      img.src = person.profile_photo_url;
      img.alt = person.name;
      photo.appendChild(img);
    } else {
      photo.textContent = person.name.slice(0, 1).toUpperCase();
    }

    const body = document.createElement("div");
    body.className = "person-body";
    const name = document.createElement("h3");
    name.textContent = person.name;
    const meta = document.createElement("p");
    meta.textContent = person.updated_at ? `Updated ${person.updated_at}` : "Known face";
    body.append(name, meta);

    const actions = document.createElement("div");
    actions.className = "person-actions";
    const capture = document.createElement("button");
    capture.type = "button";
    capture.textContent = "Use Camera Crop";
    capture.addEventListener("click", () => capturePersonPhoto(person.name));
    const forget = document.createElement("button");
    forget.type = "button";
    forget.className = "forget-button";
    forget.textContent = "Forget";
    forget.addEventListener("click", () => forgetPerson(person.name));
    actions.append(capture, forget);

    item.append(photo, body, actions);
    peopleList.appendChild(item);
  });
}

function renderEntries(entries) {
  entriesList.innerHTML = "";
  if (!entries || !entries.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "No entries captured yet";
    entriesList.appendChild(empty);
    return;
  }

  entries.forEach((entry) => {
    const item = document.createElement("article");
    item.className = "entry-card";

    const photo = document.createElement("a");
    photo.className = "entry-photo";
    photo.href = entry.full_image_url || entry.face_image_url;
    photo.target = "_blank";
    photo.rel = "noreferrer";
    if (entry.face_image_url) {
      const img = document.createElement("img");
      img.src = entry.face_image_url;
      img.alt = entry.name || "entry face";
      photo.appendChild(img);
    }

    const body = document.createElement("div");
    body.className = "entry-body";
    const name = document.createElement("h3");
    name.textContent = entry.name === "unknown" ? "Unknown visitor" : entry.name;
    const meta = document.createElement("p");
    meta.textContent = `${entry.timestamp} · score ${entry.score} · quality ${entry.quality}`;
    body.append(name, meta);

    const form = document.createElement("form");
    form.className = "entry-enroll";
    const input = document.createElement("input");
    input.name = "name";
    input.placeholder = "Name";
    input.required = true;
    input.value = entry.name !== "unknown" ? entry.name : "";
    const button = document.createElement("button");
    button.type = "submit";
    button.textContent = entry.enrolled ? "Update Name" : "Enroll";
    form.append(input, button);
    form.addEventListener("submit", (event) => enrollEntry(event, entry.id));

    const actions = document.createElement("div");
    actions.className = "entry-actions";
    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "entry-delete";
    deleteButton.textContent = "Delete";
    deleteButton.addEventListener("click", () => deleteEntry(entry.id));
    actions.appendChild(deleteButton);

    item.append(photo, body, form, actions);
    entriesList.appendChild(item);
  });
}

async function refreshEntries() {
  const params = new URLSearchParams();
  if (entryFilters.search) params.set("search", entryFilters.search);
  if (entryFilters.day) params.set("day", entryFilters.day);
  if (entryFilters.scope && entryFilters.scope !== "all") params.set("scope", entryFilters.scope);
  const response = await fetch(`/api/entries?${params.toString()}`, { cache: "no-store" });
  const data = await response.json();
  renderEntries(data.entries);
}

async function enrollEntry(event, entryId) {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const response = await fetch(`/api/entries/${entryId}/enroll`, { method: "POST", body: form });
  const data = await response.json();
  if (response.ok) {
    renderPeople(data.people);
    refreshStatus();
    refreshEntries();
  } else {
    alert(data.error || "Could not enroll entry");
  }
}

async function deleteEntry(entryId) {
  if (!window.confirm("Delete this entry?")) {
    return;
  }
  const response = await fetch(`/api/entries/${entryId}`, { method: "DELETE" });
  const data = await response.json();
  if (response.ok) {
    refreshStatus();
    refreshEntries();
  } else {
    alert(data.error || "Could not delete entry");
  }
}

async function refreshAddressBook() {
  const response = await fetch("/api/address-book", { cache: "no-store" });
  const data = await response.json();
  renderPeople(data.people);
}

async function forgetPerson(name) {
  if (!window.confirm(`Remove ${name} from face recognition? This cannot be undone.`)) return;
  const response = await fetch(`/api/address-book/${encodeURIComponent(name)}`, { method: "DELETE" });
  const data = await response.json();
  if (response.ok) {
    renderPeople(data.people);
    refreshStatus();
  } else {
    alert(data.error || "Could not forget person");
  }
}

async function capturePersonPhoto(name) {
  const form = new FormData();
  form.set("name", name);
  photoEnrollResult.textContent = `Capturing ${name}`;
  const response = await fetch("/api/address-book/capture", { method: "POST", body: form });
  const data = await response.json();
  photoEnrollResult.textContent = data.message || data.error || "Done";
  if (response.ok) {
    renderPeople(data.people);
  }
}

async function refreshStatus() {
  const response = await fetch("/api/status", { cache: "no-store" });
  const data = await response.json();
  const state = data.stream || "unknown";
  statusEl.textContent = state;
  statusEl.className = `status ${state}`;
  setText("cameraHost", data.camera_host);
  setText("cameraUser", data.camera_user);
  setText("passwordSet", data.camera_password_set ? "set" : "missing");
  setText("frames", String(data.frames || 0));
  setText("deepstream", data.deepstream);
  setText("lastError", data.last_error || "-");
  renderFaces(data.faces, data.known_faces);
  renderRecentFaces(data.recent_faces);
  const enabled = data.entry_capture_enabled !== false;
  captureToggleBtn.textContent = enabled ? "Capture: On" : "Capture: Off";
  captureToggleBtn.className = enabled ? "capture-on" : "capture-off";
}

document.getElementById("reloadVideo").addEventListener("click", () => {
  videoEl.src = `/video.mjpg?t=${Date.now()}`;
});

captureToggleBtn.addEventListener("click", async () => {
  const response = await fetch("/api/capture/toggle", { method: "POST" });
  const data = await response.json();
  if (response.ok) {
    const enabled = data.entry_capture_enabled;
    captureToggleBtn.textContent = enabled ? "Capture: On" : "Capture: Off";
    captureToggleBtn.className = enabled ? "capture-on" : "capture-off";
  }
});

enrollForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(enrollForm);
  enrollResult.textContent = "Starting enrollment";
  const response = await fetch("/api/enroll", { method: "POST", body: form });
  const data = await response.json();
  enrollResult.textContent = data.message || data.error || "Done";
});

photoEnrollForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(photoEnrollForm);
  photoEnrollResult.textContent = "Uploading photo";
  const response = await fetch("/api/address-book/upload", { method: "POST", body: form });
  const data = await response.json();
  photoEnrollResult.textContent = data.message || data.error || "Done";
  if (response.ok) {
    photoEnrollForm.reset();
    renderPeople(data.people);
    refreshStatus();
  }
});

document.getElementById("refreshAddressBook").addEventListener("click", refreshAddressBook);
document.getElementById("refreshEntries").addEventListener("click", refreshEntries);
entrySearch.addEventListener("input", () => {
  entryFilters.search = entrySearch.value.trim();
  refreshEntries();
});
entryDay.addEventListener("change", () => {
  entryFilters.day = entryDay.value;
  refreshEntries();
});
entryScope.addEventListener("change", () => {
  entryFilters.scope = entryScope.value;
  refreshEntries();
});

document.querySelectorAll(".nav-button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll(".nav-button").forEach((item) => item.classList.remove("active"));
    document.querySelectorAll(".view").forEach((view) => view.classList.remove("active"));
    button.classList.add("active");
    document.getElementById(button.dataset.view).classList.add("active");
    if (button.dataset.view === "addressBookView") {
      refreshAddressBook();
    }
    if (button.dataset.view === "entriesView") {
      refreshEntries();
    }
  });
});

refreshStatus();
refreshAddressBook();
refreshEntries();
setInterval(refreshStatus, 3000);
setInterval(refreshEntries, 10000);

videoEl.src = "/video.mjpg";
