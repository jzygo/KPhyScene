"use strict";

const one = (selector, root = document) => root.querySelector(selector);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];

function setIcon(button, name) {
  one("use", button).setAttribute("href", "assets/icons.svg#" + name);
}

/* Navigation */
const menuToggle = one("#menu-toggle");
const navigation = one("#navigation");

function setMenu(open) {
  menuToggle.setAttribute("aria-expanded", String(open));
  menuToggle.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
  navigation.classList.toggle("is-open", open);
  setIcon(menuToggle, open ? "close" : "menu");
}

menuToggle.addEventListener("click", () => setMenu(menuToggle.getAttribute("aria-expanded") !== "true"));
navigation.addEventListener("click", () => setMenu(false));
document.addEventListener("click", (event) => {
  if (!event.target.closest(".masthead")) setMenu(false);
});
matchMedia("(min-width: 861px)").addEventListener("change", () => setMenu(false));

/* Articulated parts in the kitchen cutaway */
const joints = {
  cupboard: { name: "Cupboard door", type: "Revolute joint", image: "cupboard-detail" },
  drawer: { name: "Sliding drawer", type: "Prismatic joint", image: "drawer-detail" },
  refrigerator: { name: "Refrigerator door", type: "Revolute joint", image: "refrigerator-detail" }
};
const jointDetail = one("#joint-detail");
const jointButtons = all("[data-joint]");
let activePin;

function closeJoint(restoreFocus = false) {
  jointDetail.hidden = true;
  if (activePin) {
    activePin.setAttribute("aria-expanded", "false");
    if (restoreFocus) activePin.focus({ preventScroll: true });
    activePin = null;
  }
}

for (const button of jointButtons) {
  button.addEventListener("click", () => {
    const alreadyOpen = activePin === button;
    closeJoint();
    if (alreadyOpen) return;
    const joint = joints[button.dataset.joint];
    activePin = button;
    one("#joint-name").textContent = joint.name;
    one("#joint-type").textContent = joint.type;
    one("#joint-image").src = "assets/images/" + joint.image + ".webp";
    jointDetail.hidden = false;
    button.setAttribute("aria-expanded", "true");
  });
}
one(".joint-close").addEventListener("click", () => closeJoint(true));
document.addEventListener("click", (event) => {
  if (!event.target.closest(".joint-pin, .joint-detail")) closeJoint();
});
document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (activePin) closeJoint(true);
  if (navigation.classList.contains("is-open")) {
    setMenu(false);
    menuToggle.focus();
  }
});

/* The two five-second clips share one playhead. */
const prediction = one("#prediction");
const reference = one("#reference");
const pair = [prediction, reference];
const motionPlay = one("#motion-play");
const timeInput = one("#motion-time");
const timeDisplay = one("#time-display");
const errorMessage = one("#motion-error");
const openTime = 2.45;
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const connection = navigator.connection;
let room = "kitchen";
let example = "02";
let playhead = openTime;
let motionPlayPreference = null;
let playerVisible = false;
let sourcesRequested = false;
let starting = false;
let syncFrame = 0;
let playbackVersion = 0;

function shouldConserveData() {
  return connection?.saveData || ["slow-2g", "2g"].includes(connection?.effectiveType);
}

function automaticPlaybackAllowed() {
  return !reducedMotion.matches && !shouldConserveData();
}

function pageAllowsPlayback() {
  return !document.hidden && !one("dialog[open]");
}

/* Scrolling past a player on the way to another section shouldn't download it. */
function observePlaybackArea(element, onVisibility) {
  let timer;
  function afterScroll() {
    clearTimeout(timer);
    timer = setTimeout(() => {
      window.removeEventListener("scroll", afterScroll);
      onVisibility(true);
    }, 160);
  }
  new IntersectionObserver((entries) => {
    const entry = entries[entries.length - 1];
    if (entry.intersectionRatio >= 0.1) {
      window.addEventListener("scroll", afterScroll, { passive: true });
      afterScroll();
    } else {
      window.removeEventListener("scroll", afterScroll);
      clearTimeout(timer);
      onVisibility(false);
    }
  }, { threshold: 0.1 }).observe(element);
}

function sceneClipPath(clip) {
  return "assets/scenes/" + room + "-" + example + "-" + clip.id;
}

function paintTime(time) {
  playhead = Math.min(Number(timeInput.max), Math.max(0, time));
  timeInput.value = String(playhead);
  timeInput.style.setProperty("--progress", (playhead / Number(timeInput.max) * 100) + "%");
  const seconds = playhead.toFixed(1);
  timeInput.setAttribute("aria-valuetext", seconds + " seconds");
  timeDisplay.textContent = seconds + " / 5 s";
}

function paintPlay(playing) {
  motionPlay.setAttribute("aria-pressed", String(playing));
  motionPlay.setAttribute("aria-label", playing ? "Pause joint motion" : "Play joint motion");
  setIcon(motionPlay, playing ? "pause" : "play");
}

function pausePair() {
  playbackVersion += 1;
  starting = false;
  cancelAnimationFrame(syncFrame);
  for (const clip of pair) clip.pause();
  paintPlay(false);
}

function requestSources() {
  if (sourcesRequested) return;
  sourcesRequested = true;
  for (const clip of pair) {
    clip.preload = "auto";
    clip.src = sceneClipPath(clip) + ".mp4";
  }
}

function shouldPlay() {
  return (motionPlayPreference ?? automaticPlaybackAllowed()) && playerVisible && pageAllowsPlayback();
}

function followPlayhead() {
  if (!shouldPlay() || prediction.paused) return;
  if (!reference.seeking && Math.abs(prediction.currentTime - reference.currentTime) > 0.075) {
    reference.currentTime = prediction.currentTime;
  }
  paintTime(prediction.currentTime);
  syncFrame = requestAnimationFrame(followPlayhead);
}

function updatePlayback() {
  if (!shouldPlay()) {
    pausePair();
    return;
  }
  requestSources();
  if (starting || pair.some((clip) => clip.readyState < 3 || clip.seeking)) return;
  if (pair.every((clip) => !clip.paused)) return;

  starting = true;
  const version = ++playbackVersion;
  Promise.all(pair.map((clip) => clip.play())).then(() => {
    if (version !== playbackVersion) return;
    starting = false;
    paintPlay(true);
    cancelAnimationFrame(syncFrame);
    followPlayhead();
  }).catch((error) => {
    if (version !== playbackVersion) return;
    pausePair();
    if (error.name !== "AbortError") motionPlayPreference = false;
  });
}

function handleMediaError(event) {
  if (!event.target.error) return;
  motionPlayPreference = false;
  pausePair();
  errorMessage.hidden = false;
  errorMessage.textContent = "The clips could not load. Press play to try again.";
}

for (const clip of pair) {
  clip.addEventListener("loadedmetadata", () => { clip.currentTime = playhead; });
  clip.addEventListener("canplay", updatePlayback);
  clip.addEventListener("seeked", updatePlayback);
  clip.addEventListener("error", handleMediaError);
  clip.addEventListener("waiting", () => {
    if (!shouldPlay() || clip.readyState >= 3 || pair.every((item) => item.paused)) return;
    pausePair();
  });
}

function selectScene(nextRoom, nextExample) {
  if (nextRoom === room && nextExample === example) return;
  room = nextRoom;
  example = nextExample;
  pausePair();
  paintTime(openTime);
  errorMessage.hidden = true;
  sourcesRequested = false;
  for (const clip of pair) {
    clip.preload = "none";
    clip.poster = sceneClipPath(clip) + ".webp";
    if (clip.hasAttribute("src")) {
      clip.removeAttribute("src");
      clip.load();
    }
    const description = clip === prediction ? "KPhyScene predicted" : "Ground-truth";
    clip.setAttribute("aria-label", description + " joint motion in " + room + " " + Number(example));
  }
  for (const item of all("[data-room]")) item.setAttribute("aria-pressed", String(item.dataset.room === room));
  for (const item of all("[data-example]")) item.setAttribute("aria-pressed", String(item.dataset.example === example));
  one("#scene-status").textContent = room + " " + Number(example) + " selected.";
  updatePlayback();
}

for (const item of all("[data-room]")) item.addEventListener("click", () => selectScene(item.dataset.room, example));
for (const item of all("[data-example]")) item.addEventListener("click", () => selectScene(room, item.dataset.example));

motionPlay.addEventListener("click", () => {
  motionPlayPreference = !(sourcesRequested && shouldPlay());
  if (!errorMessage.hidden) {
    errorMessage.hidden = true;
    sourcesRequested = false;
  }
  updatePlayback();
});
timeInput.addEventListener("input", () => {
  motionPlayPreference = false;
  pausePair();
  paintTime(Number(timeInput.value));
  requestSources();
  for (const clip of pair) {
    if (clip.readyState >= 1) clip.currentTime = playhead;
  }
});

observePlaybackArea(one("#comparison"), (visible) => {
  playerVisible = visible;
  updatePlayback();
});

/* Keep the atlas in its native player so it can also be inspected full screen. */
const atlas = one("#articulation-atlas");
const [compactAtlas, fullAtlas] = all("source", atlas);
const compactViewport = matchMedia(compactAtlas.media);
let atlasVisible = false;
let atlasPlayPreference = null;
let atlasPausedByPage = false;

function selectAtlasSource() {
  if (atlas.readyState !== 0 || !atlas.paused) return;
  const useCompact = compactViewport.matches || shouldConserveData() || connection?.effectiveType === "3g";
  const source = useCompact ? compactAtlas : fullAtlas;
  if ((atlas.src || atlas.currentSrc) !== source.src) atlas.src = source.src;
}

function updateAtlasPlayback() {
  const inView = atlasVisible || document.fullscreenElement === atlas || atlas.webkitDisplayingFullscreen;
  if (inView && pageAllowsPlayback() && (atlasPlayPreference ?? automaticPlaybackAllowed())) {
    if (atlas.paused) {
      atlas.play().catch((error) => {
        if (error.name === "NotAllowedError") atlasPlayPreference = false;
      });
    }
  } else if (!atlas.paused) {
    atlasPausedByPage = true;
    atlas.pause();
  }
}

atlas.addEventListener("play", () => {
  if (!(atlasPlayPreference ?? automaticPlaybackAllowed())) atlasPlayPreference = true;
});
atlas.addEventListener("pause", () => {
  if (!atlasPausedByPage && pageAllowsPlayback()) atlasPlayPreference = false;
  atlasPausedByPage = false;
});
observePlaybackArea(atlas, (visible) => {
  atlasVisible = visible;
  updateAtlasPlayback();
});

function updateInlinePlayback() {
  updatePlayback();
  updateAtlasPlayback();
}

selectAtlasSource();
compactViewport.addEventListener("change", selectAtlasSource);
connection?.addEventListener("change", selectAtlasSource);
document.addEventListener("visibilitychange", updateInlinePlayback);
reducedMotion.addEventListener("change", updateInlinePlayback);
connection?.addEventListener("change", updateInlinePlayback);

/* Method illustrations and evaluation tables */
for (const button of all("[data-step]")) {
  button.addEventListener("click", () => {
    for (const item of all("[data-step]")) {
      const selected = item === button;
      item.setAttribute("aria-expanded", String(selected));
      document.getElementById(item.getAttribute("aria-controls")).hidden = !selected;
    }
    for (const panel of all("[data-panel]")) panel.hidden = panel.dataset.panel !== button.dataset.step;
  });
}

for (const button of all("[data-result]")) {
  button.addEventListener("click", () => {
    for (const item of all("[data-result]")) item.setAttribute("aria-pressed", String(item === button));
    for (const panel of all("[data-result-panel]")) panel.hidden = panel.dataset.resultPanel !== button.dataset.result;
  });
}

/* Native dialogs keep keyboard focus with expanded media. */
const filmDialog = one("#film-dialog");
const film = one("#film-player");

function openDialog(dialog) {
  if (!dialog.open) dialog.showModal();
  for (const clip of all(".dense-player video")) {
    if (!clip.paused) clip.pause();
  }
  updateInlinePlayback();
}

for (const link of all("[data-film]")) {
  link.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    one("#film-title").textContent = link.dataset.title;
    film.poster = "assets/media/" + link.dataset.film + ".webp";
    film.src = link.getAttribute("href");
    openDialog(filmDialog);
    film.play().catch(() => { /* Native controls remain available when autoplay is restricted. */ });
  });
}

for (const trigger of all("[data-open]")) {
  trigger.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    openDialog(document.getElementById(trigger.dataset.open));
  });
}

for (const dialog of all("dialog")) {
  one(".dialog-close", dialog).addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) dialog.close();
  });
  dialog.addEventListener("close", () => {
    if (dialog === filmDialog) {
      film.pause();
      film.removeAttribute("src");
      film.removeAttribute("poster");
      film.load();
    }
    updateInlinePlayback();
  });
}

/* The settling clip contains both simulations, aligned frame for frame. */
function createDensePlayer(element) {
  const video = one("video", element);
  const transport = one(".dense-transport", element);
  const toggle = one(".dense-play", element);
  const expand = one(".dense-expand", element);
  const timeline = one("input[type=range]", element);
  const clock = one(".dense-time", element);
  const error = one(".dense-error", element);
  const name = element.dataset.clip;
  const fps = 30;
  const lastFrame = Number(timeline.max);
  const posterFrame = Number(timeline.defaultValue);
  let source = video.getAttribute("src");
  let frame = posterFrame;
  let showingPoster = true;
  let pendingFrame = null;
  let requested = false;
  let revision = 0;

  function draw(nextFrame) {
    frame = Math.max(0, Math.min(lastFrame, Math.round(nextFrame)));
    timeline.value = String(frame);
    timeline.style.setProperty("--progress", (100 * frame / lastFrame) + "%");
    const seconds = (frame / fps).toFixed(1);
    timeline.setAttribute("aria-valuetext", seconds + " seconds");
    clock.textContent = seconds + " / " + ((lastFrame + 1) / fps) + " s";
  }

  function updateButton() {
    const playing = !video.paused && !video.ended;
    const action = playing ? "Pause" : frame === lastFrame ? "Replay" : "Play";
    setIcon(toggle, playing ? "pause" : "play");
    one("span", toggle).textContent = action === "Play" && name === "orbit" ? "Play orbit" : action;
    toggle.setAttribute("aria-label", action + " " + name);
  }

  function showError(message) {
    error.textContent = message;
    error.hidden = false;
  }

  function pause() {
    revision++;
    if (!video.paused) video.pause();
    updateButton();
  }

  function seek(nextFrame) {
    showingPoster = false;
    draw(nextFrame);
    if (requested && video.readyState >= 1) {
      pendingFrame = null;
      video.currentTime = frame / fps;
    } else {
      pendingFrame = frame;
      if (!requested) {
        requested = true;
        video.preload = "auto";
        video.src = source;
        video.load();
      }
    }
  }

  function play() {
    error.hidden = true;
    if (video.error) requested = false;
    seek(frame === lastFrame ? 0 : frame);
    const attempt = ++revision;
    video.play().catch((reason) => {
      if (attempt !== revision || reason.name === "AbortError") return;
      updateButton();
      showError("Playback could not start. Press play to retry.");
    });
    updateButton();
  }

  function togglePlayback() {
    if (video.paused || video.ended) play();
    else pause();
  }

  function setMedia(stem, preservePosition = false) {
    if (source === stem + ".mp4") return;
    const existingFrame = frame;
    const restore = preservePosition && !showingPoster;
    const resume = restore && !video.paused && !video.ended;
    pause();
    pendingFrame = null;
    requested = false;
    showingPoster = true;
    error.hidden = true;
    source = stem + ".mp4";
    video.preload = "none";
    video.poster = stem + ".webp";
    if (video.hasAttribute("src")) {
      video.removeAttribute("src");
      video.load();
    }
    draw(restore ? existingFrame : posterFrame);
    if (resume) play();
    else if (restore) seek(existingFrame);
    updateButton();
  }

  video.addEventListener("loadedmetadata", () => {
    if (pendingFrame !== null) {
      video.currentTime = pendingFrame / fps;
      pendingFrame = null;
    }
  });
  video.addEventListener("timeupdate", () => {
    if (!showingPoster && pendingFrame === null && video.readyState >= 2) draw(video.currentTime * fps);
  });
  video.addEventListener("play", updateButton);
  video.addEventListener("pause", updateButton);
  video.addEventListener("ended", () => { draw(lastFrame); updateButton(); });
  video.addEventListener("error", () => {
    if (video.error) showError("The video could not load. Press play to retry.");
  });
  timeline.addEventListener("input", () => {
    const target = timeline.valueAsNumber;
    pause();
    seek(target);
    updateButton();
  });
  toggle.addEventListener("click", togglePlayback);
  video.addEventListener("click", togglePlayback);
  expand.hidden = !document.fullscreenEnabled && !video.webkitEnterFullscreen;
  expand.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement === element) await document.exitFullscreen();
      else if (document.fullscreenEnabled) await element.requestFullscreen();
      else if (video.readyState >= 1) video.webkitEnterFullscreen();
      else window.open(source, "_blank", "noopener");
    } catch {
      showError("Full screen is unavailable in this window.");
    }
  });
  document.addEventListener("fullscreenchange", () => {
    const label = document.fullscreenElement === element ? "Exit full screen" : "Expand " + name;
    expand.title = label;
    expand.setAttribute("aria-label", label);
  });
  new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting && document.fullscreenElement !== element) pause();
  }).observe(element);
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });

  video.controls = false;
  video.removeAttribute("src");
  video.load();
  transport.hidden = false;
  draw(posterFrame);
  updateButton();
  return { setMedia };
}

const shelfScenes = {
  single: {
    count: 25,
    views: [
      "A black cabinet holding bottles, bowls, and boxes against a kitchen wall.",
      "The same cabinet and its contents from a second camera angle."
    ]
  },
  twin: {
    count: 49,
    views: [
      "Two open kitchen cabinets filled with bottles, packages, and bowls.",
      "The cabinet pair from another angle, with objects on top and inside the shelves."
    ]
  }
};
const orbitPlayer = createDensePlayer(one("#orbit-player"));
const settlingElement = one("#settling-player");
const settlingPlayer = createDensePlayer(settlingElement);
const tabletComparison = matchMedia("(min-width: 36rem) and (max-width: 59.999rem)");
const landscape = matchMedia("(orientation: landscape)");
let shelf = "twin";

function updateSettlingLayout(preservePosition) {
  const wide = document.fullscreenElement === settlingElement ? landscape.matches : tabletComparison.matches;
  settlingElement.dataset.layout = wide ? "wide" : "stacked";
  const file = wide ? "settling-wide" : "settling";
  settlingPlayer.setMedia("assets/dense/" + shelf + "/" + file, preservePosition);
}

function selectShelf(key) {
  shelf = key;
  const scene = shelfScenes[key];
  const folder = "assets/dense/" + key + "/";
  for (const button of all("[data-shelf]")) button.setAttribute("aria-pressed", String(button.dataset.shelf === key));
  orbitPlayer.setMedia(folder + "orbit");
  updateSettlingLayout(false);
  one("#dense-orbit").setAttribute("aria-label", "360-degree orbit of the reconstructed " + scene.count + "-object scene");
  one("#dense-settling").setAttribute("aria-label", "Synchronized settling of the " + scene.count + "-object scene before and after physical optimization");
  for (const link of all("[data-view]")) {
    const number = Number(link.dataset.view);
    const src = folder + "view-" + number + ".webp";
    link.href = src;
    const image = one("img", link);
    image.src = src;
    image.alt = scene.views[number - 1];
  }
}

for (const button of all("[data-shelf]")) {
  button.addEventListener("click", () => {
    if (shelf === button.dataset.shelf) return;
    selectShelf(button.dataset.shelf);
    one("#shelf-status").textContent = "Showing the " + shelfScenes[shelf].count + "-object scene.";
  });
}
tabletComparison.addEventListener("change", () => updateSettlingLayout(true));
landscape.addEventListener("change", () => updateSettlingLayout(true));
document.addEventListener("fullscreenchange", () => updateSettlingLayout(true));
selectShelf(shelf);

for (const link of all("[data-view]")) {
  link.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    one("#reference-title").textContent = "Reference view " + link.dataset.view + " · " + shelfScenes[shelf].count + " objects";
    const enlarged = one("#enlarged-view");
    enlarged.src = link.href;
    enlarged.alt = one("img", link).alt;
    openDialog(one("#reference-dialog"));
  });
}
