const state = {
  history: [],
  isSending: false,
  isRecording: false,
  recorder: null
};

const elements = {
  chatFeed: document.getElementById("chatFeed"),
  chatForm: document.getElementById("chatForm"),
  messageInput: document.getElementById("messageInput"),
  sendButton: document.getElementById("sendButton"),
  micButton: document.getElementById("micButton"),
  clearChatButton: document.getElementById("clearChatButton"),
  statusText: document.getElementById("statusText"),
  modelName: document.getElementById("modelName"),
  nlpModelName: document.getElementById("nlpModelName"),
  asrModelName: document.getElementById("asrModelName"),
  ttsModelName: document.getElementById("ttsModelName"),
  replyAudio: document.getElementById("replyAudio"),
  promptChips: document.querySelectorAll(".prompt-chip")
};

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function renderMessage(role, content) {
  const message = document.createElement("article");
  message.className = `message ${role}`;
  message.innerHTML = `
    <div class="message-avatar">${role === "assistant" ? "AI" : "You"}</div>
    <div class="message-bubble">${escapeHtml(content)}</div>
  `;
  elements.chatFeed.appendChild(message);
  elements.chatFeed.scrollTop = elements.chatFeed.scrollHeight;
}

function setSending(isSending) {
  state.isSending = isSending;
  elements.sendButton.disabled = isSending;
  elements.micButton.disabled = isSending;
  elements.messageInput.disabled = isSending;
  elements.statusText.textContent = isSending
    ? "Backend status: generating reply..."
    : "Backend status: ready";
}

function setRecording(isRecording) {
  state.isRecording = isRecording;
  elements.sendButton.disabled = isRecording || state.isSending;
  elements.messageInput.disabled = isRecording || state.isSending;
  elements.micButton.textContent = isRecording ? "Stop Voice" : "Start Voice";
  elements.micButton.classList.toggle("recording", isRecording);

  if (isRecording) {
    elements.statusText.textContent = "Backend status: listening...";
  } else if (!state.isSending) {
    elements.statusText.textContent = "Backend status: ready";
  }
}

function updateHistory(userMessage, assistantReply) {
  state.history.push({ role: "user", content: userMessage });
  state.history.push({ role: "assistant", content: assistantReply });

  if (state.history.length > 12) {
    state.history = state.history.slice(-12);
  }
}

function playReplyAudio(audioBase64, audioMimeType) {
  if (!audioBase64) {
    return;
  }

  const audioSource = `data:${audioMimeType};base64,${audioBase64}`;
  elements.replyAudio.hidden = false;
  elements.replyAudio.src = audioSource;
  elements.replyAudio.play().catch(() => {
    elements.statusText.textContent = "Backend status: reply ready. Press play to hear it.";
  });
}

async function loadHealth() {
  try {
    const response = await fetch("/api/health");
    if (!response.ok) {
      throw new Error("Health check failed.");
    }

    const payload = await response.json();
    elements.modelName.textContent = payload.model_id;
    elements.nlpModelName.textContent = payload.nlp_model_id;
    elements.asrModelName.textContent = payload.asr_model_id;
    elements.ttsModelName.textContent = payload.tts_model_id;
    elements.statusText.textContent = "Backend status: ready";
  } catch (error) {
    elements.modelName.textContent = "Unavailable";
    elements.nlpModelName.textContent = "Unavailable";
    elements.asrModelName.textContent = "Unavailable";
    elements.ttsModelName.textContent = "Unavailable";
    elements.statusText.textContent = "Backend status: could not connect";
  }
}

async function sendMessage(message) {
  renderMessage("user", message);
  setSending(true);

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        message,
        history: state.history
      })
    });

    if (!response.ok) {
      throw new Error("The chatbot could not process the request.");
    }

    const payload = await response.json();
    renderMessage("assistant", payload.reply);
    updateHistory(message, payload.reply);
    elements.modelName.textContent = payload.model_id;
  } catch (error) {
    renderMessage(
      "assistant",
      "I ran into a problem while contacting the backend. Please make sure the server is running and try again."
    );
    elements.statusText.textContent = "Backend status: request failed";
  } finally {
    setSending(false);
    elements.messageInput.focus();
  }
}

function mergeBuffers(buffers) {
  const totalLength = buffers.reduce((sum, buffer) => sum + buffer.length, 0);
  const merged = new Float32Array(totalLength);
  let offset = 0;

  buffers.forEach((buffer) => {
    merged.set(buffer, offset);
    offset += buffer.length;
  });

  return merged;
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  function writeString(offset, text) {
    for (let index = 0; index < text.length; index += 1) {
      view.setUint8(offset + index, text.charCodeAt(index));
    }
  }

  writeString(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, samples.length * 2, true);

  let offset = 44;
  for (let index = 0; index < samples.length; index += 1) {
    const sample = Math.max(-1, Math.min(1, samples[index]));
    view.setInt16(offset, sample < 0 ? sample * 32768 : sample * 32767, true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

async function startVoiceRecording() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    elements.statusText.textContent = "Backend status: microphone is not supported in this browser";
    return;
  }

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  const audioContext = new AudioContextClass();
  const source = audioContext.createMediaStreamSource(stream);
  const processor = audioContext.createScriptProcessor(4096, 1, 1);
  const silence = audioContext.createGain();
  silence.gain.value = 0;

  const chunks = [];
  processor.onaudioprocess = (event) => {
    if (!state.isRecording) {
      return;
    }

    const channelData = event.inputBuffer.getChannelData(0);
    chunks.push(new Float32Array(channelData));
  };

  source.connect(processor);
  processor.connect(silence);
  silence.connect(audioContext.destination);

  state.recorder = {
    stream,
    audioContext,
    source,
    processor,
    silence,
    chunks
  };

  setRecording(true);
}

async function stopVoiceRecording() {
  const recorder = state.recorder;
  if (!recorder) {
    return;
  }

  setRecording(false);

  recorder.processor.disconnect();
  recorder.source.disconnect();
  recorder.silence.disconnect();
  recorder.stream.getTracks().forEach((track) => track.stop());
  await recorder.audioContext.close();
  state.recorder = null;

  const samples = mergeBuffers(recorder.chunks);
  if (!samples.length) {
    elements.statusText.textContent = "Backend status: no voice captured";
    return;
  }

  const audioBlob = encodeWav(samples, recorder.audioContext.sampleRate);
  await sendVoiceMessage(audioBlob);
}

async function sendVoiceMessage(audioBlob) {
  setSending(true);
  elements.statusText.textContent = "Backend status: transcribing speech...";

  try {
    const formData = new FormData();
    formData.append("audio", audioBlob, "speech.wav");
    formData.append("history", JSON.stringify(state.history));

    const response = await fetch("/api/speech-chat", {
      method: "POST",
      body: formData
    });

    if (!response.ok) {
      throw new Error("The speech pipeline could not process the request.");
    }

    const payload = await response.json();
    renderMessage("user", payload.transcript);
    renderMessage("assistant", payload.reply);
    updateHistory(payload.transcript, payload.reply);
    elements.modelName.textContent = payload.model_id;
    elements.asrModelName.textContent = payload.asr_model_id;
    elements.ttsModelName.textContent = payload.tts_model_id;
    playReplyAudio(payload.audio_base64, payload.audio_mime_type);
  } catch (error) {
    renderMessage(
      "assistant",
      "I could not process the voice request. Please try again or use text input."
    );
    elements.statusText.textContent = "Backend status: speech request failed";
  } finally {
    setSending(false);
    elements.messageInput.focus();
  }
}

function clearChat() {
  state.history = [];
  elements.chatFeed.innerHTML = `
    <article class="message assistant">
      <div class="message-avatar">AI</div>
      <div class="message-bubble">
        Press the microphone button, speak your question, and I will answer in text and voice.
      </div>
    </article>
  `;
  elements.replyAudio.pause();
  elements.replyAudio.removeAttribute("src");
  elements.replyAudio.hidden = true;
}

function bindEvents() {
  elements.chatForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (state.isSending) {
      return;
    }

    const message = elements.messageInput.value.trim();
    if (!message) {
      return;
    }

    elements.messageInput.value = "";
    await sendMessage(message);
  });

  elements.clearChatButton.addEventListener("click", () => {
    clearChat();
    elements.statusText.textContent = "Backend status: ready";
  });

  elements.micButton.addEventListener("click", async () => {
    if (state.isSending) {
      return;
    }

    try {
      if (state.isRecording) {
        await stopVoiceRecording();
      } else {
        await startVoiceRecording();
      }
    } catch (error) {
      setRecording(false);
      elements.statusText.textContent = "Backend status: microphone access failed";
    }
  });

  elements.promptChips.forEach((chip) => {
    chip.addEventListener("click", async () => {
      if (state.isSending) {
        return;
      }

      const promptText = chip.textContent.trim();
      elements.messageInput.value = "";
      await sendMessage(promptText);
    });
  });
}

function init() {
  bindEvents();
  loadHealth();
  elements.messageInput.focus();
}

init();
