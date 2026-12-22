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
    const player = new Audio(speech.file_url);
    player.controls = true;
    line.append(player);
    log.scrollTop = log.scrollHeight;
    player.play().catch(() => {});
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

function drawDetections(image, detections) {
  const context = frame.getContext("2d");
  frame.width = image.width;
  frame.height = image.height;
  context.drawImage(image, 0, 0);
  const unit = Math.max(image.width, image.height) / 400;
  context.lineWidth = unit * 1.5;
  context.font = `600 ${unit * 9}px Segoe UI`;
  for (const { label, bbox: [left, top, right, bottom] } of detections) {
    context.strokeStyle = "#5fe3b8";
    context.strokeRect(left, top, right - left, bottom - top);
    context.fillStyle = "#5fe3b8";
    context.fillRect(left, top, context.measureText(label).width + unit * 8, unit * 13);
    context.fillStyle = "#0b1f1e";
    context.fillText(label, left + unit * 4, top + unit * 10);
  }
}

async function look(file) {
  const summary = document.querySelector("#summary");
  const list = document.querySelector("#detections");
  const image = await createImageBitmap(file);
  drawDetections(image, []);
  document.querySelector("#dropHint").hidden = true;
  list.replaceChildren();
  summary.textContent = "Looking…";
  try {
    const result = await upload("/cv/analyze", file);
    drawDetections(image, result.detections);
    summary.textContent = result.summary;
    for (const { label, confidence } of result.detections) {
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
