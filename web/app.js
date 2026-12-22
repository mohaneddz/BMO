const api = "/api/v1";
const log = document.querySelector("#log");
const message = document.querySelector("#message");
const mic = document.querySelector("#mic");
const frame = document.querySelector("#frame");
let conversationId = null;
let recorder = null;

async function call(path, options) {
  const response = await fetch(api + path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail);
  return body;
}

const postJson = (path, payload) =>
  call(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });

function upload(path, file) {
  const form = new FormData();
  form.append("file", file);
  return call(path, { method: "POST", body: form });
}

const audioContext = new AudioContext();

async function wavePlayer(url) {
  const bytes = await (await fetch(url)).arrayBuffer();
  const samples = (await audioContext.decodeAudioData(bytes)).getChannelData(0);
  const bars = 56;
  const size = Math.floor(samples.length / bars);
  const levels = Array.from({ length: bars }, (_, bar) => {
    let sum = 0;
    for (let index = bar * size; index < (bar + 1) * size; index += 1) sum += samples[index] ** 2;
    return Math.sqrt(sum / size);
  });
  const loudest = Math.max(...levels) || 1;

  const audio = new Audio(url);
  const toggle = document.createElement("button");
  const wave = document.createElement("canvas");
  const player = document.createElement("div");
  player.className = "wave";
  toggle.type = "button";
  wave.width = 560;
  wave.height = 72;
  player.append(toggle, wave);

  function paint() {
    const context = wave.getContext("2d");
    const played = audio.duration ? audio.currentTime / audio.duration : 0;
    context.clearRect(0, 0, wave.width, wave.height);
    levels.forEach((level, bar) => {
      const height = Math.max(6, (level / loudest) * wave.height);
      context.fillStyle = bar / bars < played ? "#ffd166" : "#5fe3b8";
      context.beginPath();
      context.roundRect(bar * (wave.width / bars), (wave.height - height) / 2, 6, height, 3);
      context.fill();
    });
    toggle.textContent = audio.paused ? "▶" : "❚❚";
    toggle.setAttribute("aria-label", audio.paused ? "Play reply" : "Pause reply");
    if (!audio.paused) requestAnimationFrame(paint);
  }

  toggle.addEventListener("click", () => {
    if (!audio.paused) return audio.pause();
    audioContext.resume();
    audio.play();
  });
  for (const name of ["play", "pause", "ended", "loadedmetadata"]) audio.addEventListener(name, paint);
  wave.addEventListener("click", (event) => {
    audio.currentTime = (event.offsetX / wave.clientWidth) * audio.duration;
    paint();
  });
  paint();
  audio.play().catch(() => {});
  return player;
}

function addLine(kind, text) {
  const line = document.createElement("li");
  line.className = kind;
  line.dir = "auto";
  line.textContent = text;
  log.append(line);
  log.scrollTop = log.scrollHeight;
  return line;
}

async function send(text) {
  addLine("you", text);
  try {
    const chat = await postJson("/llm/chat", { message: text, conversation_id: conversationId });
    conversationId = chat.conversation_id;
    const line = addLine("bmo", chat.reply);
    if (!document.querySelector("#speak").checked) return;
    const speech = await postJson("/tts/synthesize", { text: chat.reply });
    line.append(await wavePlayer(speech.file_url));
    log.scrollTop = log.scrollHeight;
  } catch (error) {
    addLine("problem", error.message);
  }
}

document.querySelector("#ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const text = message.value.trim();
  if (!text) return;
  message.value = "";
  send(text);
});

mic.addEventListener("click", async () => {
  if (recorder) {
    recorder.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (error) {
    addLine("problem", `Microphone unavailable: ${error.message}`);
    return;
  }
  const chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (event) => chunks.push(event.data);
  recorder.onstop = async () => {
    stream.getTracks().forEach((track) => track.stop());
    recorder = null;
    mic.classList.remove("recording");
    mic.textContent = "Record";
    try {
      const heard = await upload("/stt/transcribe", new File(chunks, "question.webm"));
      if (heard.transcription) send(heard.transcription);
    } catch (error) {
      addLine("problem", error.message);
    }
  };
  recorder.start();
  mic.classList.add("recording");
  mic.textContent = "Stop";
});

function drawDetections(image, detections, faces = []) {
  const context = frame.getContext("2d");
  frame.width = image.width;
  frame.height = image.height;
  context.drawImage(image, 0, 0);
  const unit = Math.max(image.width, image.height) / 400;
  context.lineWidth = unit * 1.5;
  context.font = `600 ${unit * 9}px Segoe UI`;
  const boxes = [
    ...detections.map((found) => ({ label: found.label, bbox: found.bbox, color: "#5fe3b8" })),
    ...faces.map((face) => ({ label: face.name ?? "Unknown face", bbox: face.bbox, color: "#ffd166" })),
  ];
  for (const { label, color, bbox: [left, top, right, bottom] } of boxes) {
    context.strokeStyle = color;
    context.strokeRect(left, top, right - left, bottom - top);
    context.fillStyle = color;
    context.fillRect(left, top, context.measureText(label).width + unit * 8, unit * 13);
    context.fillStyle = "#0b1f1e";
    context.fillText(label, left + unit * 4, top + unit * 10);
  }
}

let picture = null;

async function look(file) {
  picture = file;
  document.querySelector("#remember").hidden = true;
  const summary = document.querySelector("#summary");
  const list = document.querySelector("#detections");
  const image = await createImageBitmap(file);
  drawDetections(image, []);
  document.querySelector("#dropHint").hidden = true;
  list.replaceChildren();
  summary.textContent = "Looking…";
  try {
    const result = await upload("/cv/analyze", file);
    drawDetections(image, result.detections, result.faces);
    document.querySelector("#remember").hidden = !result.faces.some((face) => !face.name);
    summary.textContent = result.summary;
    const known = result.faces.filter((face) => face.name)
      .map((face) => ({ label: face.name, confidence: face.similarity }));
    for (const { label, confidence } of [...known, ...result.detections]) {
      const item = document.createElement("li");
      const score = document.createElement("b");
      score.textContent = `${Math.round(confidence * 100)}%`;
      item.append(label, score);
      list.append(item);
    }
  } catch (error) {
    summary.textContent = error.message;
  }
}

document.querySelector("#remember").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData();
  form.append("name", document.querySelector("#faceName").value);
  form.append("file", picture);
  try {
    await call("/cv/faces", { method: "POST", body: form });
    look(picture);
  } catch (error) {
    document.querySelector("#summary").textContent = error.message;
  }
});

const drop = document.querySelector("#drop");
document.querySelector("#picture").addEventListener("change", (event) => look(event.target.files[0]));
drop.addEventListener("dragover", (event) => event.preventDefault());
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  look(event.dataTransfer.files[0]);
});

for (const item of document.querySelectorAll("#modules li")) {
  call(`/${item.dataset.module}/health`).then(() => item.classList.add("ready"), () => {});
}
