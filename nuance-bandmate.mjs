import {
  SCENE_TOOL,
  validScene
} from "./visual-director-tool.mjs";

let conversation = null;
let directorEnabled = false;
let micMuted = false;
let pendingScene = null;
let changingDirector = false;
let resetPending = false;
let disconnecting = false;
let sending = false;
let frame = 0;
let lastFrame = 0;
let connectionAttempt = null;
let wakeLock = null;
let keepAliveCtx = null;

const stage = document.createElement("section");
stage.id = "nuance-bandmate";
stage.innerHTML = `
  <canvas id="bandmate-avatar"
    width="256" height="256" hidden></canvas>
  <video id="bandmate-source"
    autoplay playsinline muted
    style="display:none"></video>
  <audio id="bandmate-voice" autoplay></audio>
  <div class="bandmate-controls">
    <button id="bandmate-toggle" aria-expanded="false" aria-controls="bandmate-panel">Bandmate</button>
    <div id="bandmate-panel" hidden>
    <form id="bandmate-session">
      <label for="bandmate-code">Access code</label>
      <input id="bandmate-code" type="password" autocomplete="off" maxlength="256">
      <button id="bandmate-connect">Connect</button>
    </form>
    <button id="bandmate-preview" aria-expanded="false">Preview scene</button>
    <form id="bandmate-presets" hidden></form>
    <button id="bandmate-director" disabled>
      Director: Off
    </button>
    <button id="bandmate-mic" disabled>Mic: On</button>
    <button id="bandmate-mute" disabled>Mute</button>
    <button id="bandmate-reset">Reset</button>
    <form id="bandmate-command-panel" hidden>
      <input id="bandmate-command"
        aria-label="Visual direction"
        maxlength="500"
        placeholder="Describe a visual direction"
        autocomplete="off">
      <button id="bandmate-send">Ask</button>
    </form>
    <button id="bandmate-approve" hidden>
      Apply proposed scene
    </button>
    <div id="bandmate-status" role="status"></div>
    </div>
  </div>
`;
document.body.appendChild(stage);

const style = document.createElement("style");
style.textContent = `
  #nuance-bandmate {
    position: fixed;
    right: 16px;
    bottom: 110px;
    width: 220px;
    z-index: 20;
    color: #F8FAFC;
    font: 12px system-ui, sans-serif;
    pointer-events: none;
  }
  #bandmate-avatar {
    width: 100%;
    height: auto;
    background: transparent;
    pointer-events: none;
  }
  .bandmate-controls {
    pointer-events: auto;
    padding: 6px;
    background: rgba(15,23,42,.88);
    border-radius: 8px;
    border: 1px solid rgba(13,148,136,.4);
  }
  .bandmate-controls button,
  .bandmate-controls input,
  .bandmate-controls select {
    background: #1E293B;
    color: #F8FAFC;
    border: 1px solid #0D9488;
    border-radius: 5px;
    padding: 6px;
    margin: 2px;
    font: inherit;
  }
  .bandmate-controls input {
    width: calc(100% - 22px);
  }
  .bandmate-controls button:disabled {
    opacity: .45;
  }
  #bandmate-panel {
    max-height: min(50dvh, 360px);
    overflow-y: auto;
  }
  #bandmate-status {
    padding: 4px;
    color: #CBD5E1;
    overflow-wrap: anywhere;
  }
  @media(max-width:600px) {
    #nuance-bandmate {
      right: 6px;
      bottom: 105px;
      width: 145px;
    }
    #bandmate-avatar {
      max-height: 145px;
      object-fit: contain;
    }
  }
  #nuance-bandmate [hidden] {
    display: none !important;
  }
`;
document.head.appendChild(style);

const el = id => document.getElementById(id);
const presets = el("bandmate-presets");
const sceneFields = {
  mood: "Mood",
  motion_energy: "Motion",
  lyric_emphasis: "Lyrics"
};

for (const [name, label] of Object.entries(sceneFields)) {
  const field = document.createElement("label");
  field.textContent = label + " ";
  const select = document.createElement("select");
  select.name = name;
  for (const value of SCENE_TOOL.parameters.properties[name].enum) {
    select.add(new Option(value, value));
  }
  field.append(select);
  presets.append(field);
}

const previewApply = document.createElement("button");
previewApply.textContent = "Apply preview";
presets.append(previewApply);

el("bandmate-preview").onclick = () => {
  presets.hidden = !presets.hidden;
  el("bandmate-preview").textContent = presets.hidden ? "Preview scene" : "Close preview";
  el("bandmate-preview").setAttribute("aria-expanded", String(!presets.hidden));
};

presets.onsubmit = event => {
  event.preventDefault();
  clearProposal();
  reportScene(applyScene(Object.fromEntries(new FormData(presets))));
};

const video = el("bandmate-source");
const audio = el("bandmate-voice");
const canvas = el("bandmate-avatar");
const ctx = canvas.getContext("2d", {
  willReadFrequently: true
});

const status = message => {
  el("bandmate-status").textContent = message;
};

async function startKeepAlive() {
  if ("wakeLock" in navigator && !wakeLock) {
    try {
      wakeLock = await navigator.wakeLock.request("screen");
      wakeLock.addEventListener("release", () => {
        wakeLock = null;
      });
    } catch {}
  }
  if (!keepAliveCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (AudioCtx) {
      keepAliveCtx = new AudioCtx();
      keepAliveCtx.onstatechange = () => {
        if (keepAliveCtx && keepAliveCtx.state === "suspended" && conversation) {
          void keepAliveCtx.resume().catch(() => {});
        }
      };
    }
  }
  if (keepAliveCtx && keepAliveCtx.state === "suspended") {
    await keepAliveCtx.resume().catch(() => {});
  }
}

async function stopKeepAlive() {
  if (wakeLock) {
    try {
      await wakeLock.release();
    } catch {}
    wakeLock = null;
  }
  if (keepAliveCtx) {
    try {
      await keepAliveCtx.close();
    } catch {}
    keepAliveCtx = null;
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && conversation) {
    void startKeepAlive();
  }
});

async function probeMicrophone() {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Browser does not support microphone capture (requires HTTPS or localhost).");
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false
      }
    });
  } catch (err) {
    if (err.name === "OverconstrainedError") {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } else if (err.name === "NotFoundError") {
      throw new Error("No microphone input found (NotFoundError). Check PipeWire/pavucontrol input profile.");
    } else if (err.name === "NotAllowedError") {
      throw new Error("Microphone permission denied by browser or OS settings.");
    } else {
      throw new Error(`Microphone error (${err.name}): ${err.message}`);
    }
  } finally {
    stream?.getTracks().forEach(track => track.stop());
  }
}

// Chroma-key compositor.
// Only dominant green is removed.
// Non-green video remains visible as a framed fallback.
function composite(timestamp) {
  frame = requestAnimationFrame(composite);
  // Limit processing to approximately 24 fps.
  if (timestamp - lastFrame < 42) return;
  lastFrame = timestamp;
  if (!ctx || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return;
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const scale = Math.min(
    w / video.videoWidth,
    h / video.videoHeight
  );
  const dw = video.videoWidth * scale;
  const dh = video.videoHeight * scale;
  ctx.drawImage(
    video,
    (w - dw) / 2,
    (h - dh) / 2,
    dw,
    dh
  );
  const image = ctx.getImageData(0, 0, w, h);
  const p = image.data;
  for (let i = 0; i < p.length; i += 4) {
    const r = p[i];
    const g = p[i + 1];
    const b = p[i + 2];
    const dominance = g - Math.max(r, b);
    if (g > 70 && dominance > 25) {
      const opacity = Math.max(
        0,
        1 - (dominance - 25) / 45
      );
      p[i + 3] = Math.round(p[i + 3] * opacity);
      // Reduce residual green spill.
      p[i + 1] = Math.min(
        g,
        Math.max(r, b) + 20
      );
    }
  }
  ctx.putImageData(image, 0, 0);
}

function applyScene(args) {
  if (!validScene(args)) {
    return {
      ok: false,
      message: "Unsupported visual scene."
    };
  }
  if (!window.KineticDirector) {
    return {
      ok: false,
      message: "Renderer bridge is unavailable."
    };
  }
  return window.KineticDirector.apply(args);
}

function reportScene(result) {
  status(result.ok ? result.adjustment || "Scene applied." : result.message);
}

function clearProposal(message = "Visual change canceled.") {
  if (!pendingScene) return;
  clearTimeout(pendingScene.timer);
  const proposal = pendingScene;
  pendingScene = null;
  el("bandmate-approve").hidden = true;
  proposal.resolve({
    ok: false,
    message
  });
}

async function handleTool(call) {
  if (!directorEnabled) {
    return {
      ok: false,
      message: "Visual Director is disabled."
    };
  }
  if (call.name !== SCENE_TOOL.name ||
      !validScene(call.arguments)) {
    return {
      ok: false,
      message: "Invalid visualizer request."
    };
  }
  clearProposal();
  // A user confirmation protects against commands
  // accidentally inferred from background music.
  return new Promise(resolve => {
    pendingScene = {
      args: call.arguments,
      resolve,
      timer: setTimeout(() => {
        clearProposal("Visual change expired.");
        status("Visual change expired.");
      }, 12000)
    };
    el("bandmate-approve").hidden = false;
    status(
      `Proposed: ${call.arguments.mood}, ` +
      `${call.arguments.motion_energy} motion, ` +
      `${call.arguments.lyric_emphasis} lyrics.`
    );
  });
}

el("bandmate-approve").onclick = () => {
  if (!pendingScene || !directorEnabled) return;
  const proposal = pendingScene;
  pendingScene = null;
  clearTimeout(proposal.timer);
  el("bandmate-approve").hidden = true;
  let result;
  try {
    result = applyScene(proposal.args);
  } catch {
    result = {
      ok: false,
      message: "Renderer could not apply the scene."
    };
  }
  proposal.resolve(result);
  reportScene(result);
};

async function setDirector(enabled) {
  if (!conversation || changingDirector) return;
  const active = conversation;
  changingDirector = true;
  el("bandmate-director").disabled = true;
  directorEnabled = false;
  clearProposal();
  try {
    await conversation.setTools(
      enabled ? [SCENE_TOOL] : []
    );
    if (conversation !== active) return;
    if (resetPending) return;
    directorEnabled = enabled;
    el("bandmate-director").textContent =
      `Director: ${enabled ? "On" : "Off"}`;
    el("bandmate-command-panel").hidden = !enabled;
    if (enabled) status("Describe the scene you want.");
  } catch {
    if (conversation === active) {
      el("bandmate-director").textContent = "Director: Off";
      el("bandmate-command-panel").hidden = true;
      status("Could not change director mode.");
    }
  } finally {
    changingDirector = false;
    if (conversation === active) el("bandmate-director").disabled = false;
    if (resetPending) {
      resetPending = false;
      void setDirector(false);
    }
  }
}

async function disconnect(customStatus = "Bandmate disconnected.") {
  if (disconnecting) return;
  disconnecting = true;
  connectionAttempt?.abort();
  connectionAttempt = null;
  el("bandmate-connect").disabled = true;
  directorEnabled = false;
  micMuted = false;
  clearProposal();
  cancelAnimationFrame(frame);
  canvas.hidden = true;
  await stopKeepAlive();
  const old = conversation;
  conversation = null;
  if (old) {
    try {
      await old.disconnect();
    } catch {}
  }
  video.srcObject = null;
  audio.srcObject = null;
  el("bandmate-connect").textContent = "Connect";
  el("bandmate-director").disabled = true;
  el("bandmate-director").textContent = "Director: Off";
  el("bandmate-mic").disabled = true;
  el("bandmate-mic").textContent = "Mic: On";
  el("bandmate-mute").disabled = true;
  el("bandmate-command-panel").hidden = true;
  disconnecting = false;
  el("bandmate-connect").disabled = false;
  if (customStatus !== null) status(customStatus);
}

async function connect() {
  if (connectionAttempt || disconnecting) return;
  const code = el("bandmate-code").value.trim();
  if (!code) {
    status("Enter your Bandmate access code.");
    el("bandmate-code").focus();
    return;
  }
  const attempt = new AbortController();
  connectionAttempt = attempt;
  el("bandmate-connect").textContent = "Cancel";
  try {
    status("Checking microphone…");
    await probeMicrophone();
    if (attempt.signal.aborted) return;

    status("Loading Nuance…");
    async function getToken() {
      const response = await fetch("/api/nuance-token", {
        method: "POST",
        credentials: "same-origin",
        headers: { "X-Bandmate-Access-Code": code },
        signal: attempt.signal
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok || typeof result.token !== "string" || !result.token) {
        throw new Error(
          result.error || `Nuance session request failed (HTTP ${response.status} ${response.statusText}).`
        );
      }
      return result.token;
    }

    const { createNuanceConversation } =
      await import("https://esm.sh/@nuancelabs/js-sdk@0.40.0");
    if (attempt.signal.aborted) return;

    status("Requesting a Nuance session…");
    const c = createNuanceConversation({
      token: getToken,
      mediaDevices: {
        cameraEnabled: false
      },
      greenScreen: true,
      maxSessionSeconds: 300
    });
    conversation = c;

    c.onToolCall(async call => {
      if (conversation !== c) return;
      let result;
      try {
        result = await handleTool(call);
      } catch {
        result = {
          ok: false,
          message: "Scene request failed."
        };
      }
      try {
        await c.sendToolResult(call.callId, result);
      } catch {
        status("Could not deliver the tool result.");
      }
    });

    c.onChange(event => {
      if (conversation !== c) return;
      if (event.type === "tracks-changed") {
        const videoTrack = c.avatar?.videoTrack;
        const audioTrack = c.avatar?.audioTrack;
        if (videoTrack) videoTrack.attach(video);
        else video.srcObject = null;
        if (audioTrack) audioTrack.attach(audio);
        else audio.srcObject = null;
        canvas.hidden = !videoTrack;
        cancelAnimationFrame(frame);
        lastFrame = 0;
        if (videoTrack) frame = requestAnimationFrame(composite);
      }
      if (event.type === "avatar-presented") {
        status("Bandmate ready. Mic is live.");
      }
      if (event.type === "session-ended") {
        console.warn("Nuance session ended", event.reason);
        const reason = typeof event.reason === "string" ? event.reason : "";
        void disconnect(
          reason ? `Nuance ended the session: ${reason}` : "Nuance ended the session."
        );
      }
    });

    status("Connecting to Nuance. Allow microphone access if prompted.");
    await c.connect();
    if (conversation !== c) return;

    // Keep user microphone active and prevent OS/browser suspension.
    await startKeepAlive();
    if (typeof c.user?.unmuteAudio === "function") {
      await c.user.unmuteAudio();
    }
    micMuted = false;

    await c.setTools([]);
    if (conversation !== c) return;

    el("bandmate-connect").textContent = "Disconnect";
    el("bandmate-director").disabled = false;
    el("bandmate-mic").disabled = false;
    el("bandmate-mic").textContent = "Mic: On";
    el("bandmate-mute").disabled = false;
    status("Connected. Mic is on; Director is off.");
  } catch (error) {
    if (attempt.signal.aborted) return;
    console.error("Bandmate connection error:", error);
    const errorMessage = error?.message || "Connection failed.";
    await disconnect(errorMessage);
  } finally {
    if (connectionAttempt === attempt) connectionAttempt = null;
  }
}

el("bandmate-session").onsubmit = event => {
  event.preventDefault();
  void (conversation || connectionAttempt ? disconnect() : connect());
};

el("bandmate-toggle").onclick = () => {
  const panel = el("bandmate-panel");
  panel.hidden = !panel.hidden;
  const toggle = el("bandmate-toggle");
  toggle.setAttribute("aria-expanded", String(!panel.hidden));
  toggle.textContent = panel.hidden ? "Bandmate" : "Close Bandmate";
  if (panel.hidden && (conversation || connectionAttempt)) void disconnect();
};

el("bandmate-director").onclick = () => {
  void setDirector(!directorEnabled);
};

el("bandmate-mic").onclick = async () => {
  if (!conversation?.user) return;
  const targetMuted = !micMuted;
  el("bandmate-mic").disabled = true;
  try {
    if (targetMuted) {
      await conversation.user.muteAudio();
    } else {
      await conversation.user.unmuteAudio();
    }
    micMuted = targetMuted;
    el("bandmate-mic").textContent = micMuted ? "Mic: Off" : "Mic: On";
    status(micMuted ? "Microphone muted." : "Microphone active.");
  } catch (err) {
    console.error("Failed to toggle mic:", err);
    status("Could not toggle microphone state.");
  } finally {
    if (conversation) el("bandmate-mic").disabled = false;
  }
};

el("bandmate-mute").onclick = () => {
  audio.muted = !audio.muted;
  el("bandmate-mute").textContent =
    audio.muted ? "Unmute" : "Mute";
};

el("bandmate-command-panel").onsubmit = async event => {
  event.preventDefault();
  if (!conversation || !directorEnabled || sending) return;
  const active = conversation;
  const input = el("bandmate-command");
  const text = input.value.trim();
  if (!text) return;
  clearProposal();
  sending = true;
  status("Sending visual direction…");
  el("bandmate-send").disabled = true;
  try {
    await active.sendInterfaceEvent({
      type: "response.item.create",
      item: {
        type: "message",
        role: "user",
        content: text
      }
    });
    if (conversation !== active || !directorEnabled) return;
    await active.sendInterfaceEvent({ type: "response.create" });
    if (input.value.trim() === text) input.value = "";
  } catch {
    if (conversation === active) status("Could not send the request.");
  } finally {
    sending = false;
    el("bandmate-send").disabled = false;
  }
};

el("bandmate-reset").onclick = () => {
  clearProposal();
  window.KineticDirector?.reset();
  presets.reset();
  if (changingDirector) resetPending = true;
  else void setDirector(false);
  status("Original visualizer restored.");
};
