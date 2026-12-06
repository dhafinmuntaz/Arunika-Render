const RELEASE_REPO = "yourname/arunika-render-releases";
const RELEASE_TAG = "v0.2.0-alpha";
const INSTALLER_ASSET = "ArunikaRender-Setup-0.2.0-alpha.exe";
const INSTALLER_SHA256 = "11640b5f08114d01201e04b4d88039dfd6509eff8305764191ab086673f6c7e4";
const EXTENSION_INSTALLER_ASSET = "ArunikaLiveSync-SketchUp-Setup-0.2.0-alpha.exe";
const EXTENSION_INSTALLER_SHA256 = "354162f962977f7e191a98e20f18f171d5875e05681e97243c933e0a3c3670d7";
const EXTENSION_ASSET = "ArunikaLiveSync.rbz";
const EXTENSION_SHA256 = "32c8f8f53b7bd1a05267efae097f80754c7a6653410ac1ffc6a2030ab4ae7f94";

const releaseBtn = document.getElementById("installer-release-link");
const extensionInstallerBtn = document.getElementById("extension-installer-link");
const extensionRbzBtn = document.getElementById("extension-rbz-link");
const statusLine = document.getElementById("release-status");
const copyBtn = document.getElementById("copy-sha256");

const isConfigured = !RELEASE_REPO.includes("YOUR_GITHUB_USERNAME");
const assetUrl = (asset) => `https://github.com/${RELEASE_REPO}/releases/download/${RELEASE_TAG}/${asset}`;

const wireReleaseButton = (btn, asset, configuredLabel) => {
  if (!btn) return;
  if (isConfigured) {
    btn.href = assetUrl(asset);
    btn.rel = "noopener noreferrer";
    btn.textContent = configuredLabel;
  } else {
    btn.addEventListener("click", (event) => {
      event.preventDefault();
      if (statusLine) {
        statusLine.hidden = false;
        statusLine.textContent = `Set RELEASE_REPO in release.js to your public GitHub repository with ${asset} attached under release ${RELEASE_TAG}.`;
      }
    });
  }
};

wireReleaseButton(releaseBtn, INSTALLER_ASSET, "Download Studio installer");
wireReleaseButton(extensionInstallerBtn, EXTENSION_INSTALLER_ASSET, "Download SketchUp installer");
wireReleaseButton(extensionRbzBtn, EXTENSION_ASSET, "Download manual .rbz");

if (copyBtn) {
  const defaultLabel = copyBtn.textContent;
  const checksumText = [
    `${INSTALLER_SHA256}  ${INSTALLER_ASSET}`,
    `${EXTENSION_INSTALLER_SHA256}  ${EXTENSION_INSTALLER_ASSET}`,
    `${EXTENSION_SHA256}  ${EXTENSION_ASSET}`,
  ].join("\n");

  copyBtn.addEventListener("click", async () => {
    let copied = false;
    try {
      await navigator.clipboard.writeText(checksumText);
      copied = true;
    } catch {
      const area = document.createElement("textarea");
      area.value = checksumText;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try { copied = document.execCommand("copy"); } catch {}
      area.remove();
    }
    copyBtn.textContent = copied ? "Copied all 3 SHA-256 checksums" : "Copy failed";
    if (statusLine && copied) {
      statusLine.hidden = false;
      statusLine.textContent = `Studio: ${INSTALLER_SHA256.slice(0, 12)}... | SketchUp Setup: ${EXTENSION_INSTALLER_SHA256.slice(0, 12)}... | RBZ: ${EXTENSION_SHA256.slice(0, 12)}...`;
    }
    window.setTimeout(() => { copyBtn.textContent = defaultLabel; }, 2200);
  });
}

const pauseIcon = '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="4" y="3" width="2.8" height="10" rx="1"/><rect x="9.2" y="3" width="2.8" height="10" rx="1"/></svg>';
const playIcon = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3.4l7.5 4.6-7.5 4.6z"/></svg>';

function setupResponsiveVideo(videoEl, pauseBtn = null) {
  if (!videoEl) return;
  const mobileSource = videoEl.dataset.mobileSrc;
  const desktopSource = videoEl.dataset.desktopSrc;
  const mobileMq = window.matchMedia("(max-width: 639px)");
  const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let loaded = false;

  const syncPauseButton = () => {
    if (!pauseBtn) return;
    const paused = videoEl.paused;
    pauseBtn.innerHTML = paused ? playIcon : pauseIcon;
    pauseBtn.setAttribute("aria-label", paused ? "Play walkthrough video" : "Pause walkthrough video");
    pauseBtn.setAttribute("aria-pressed", String(paused));
  };

  const applySource = () => {
    const target = mobileMq.matches ? mobileSource : desktopSource;
    if (!target || videoEl.getAttribute("src") === target) return;
    videoEl.preload = "metadata";
    videoEl.src = target;
    loaded = true;
    const userPaused = pauseBtn && pauseBtn.getAttribute("aria-pressed") === "true";
    if (!reducedMotion() && !userPaused) {
      videoEl.play().catch(() => {});
    }
  };

  if ("IntersectionObserver" in window) {
    const obs = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          applySource();
          obs.disconnect();
        }
      },
      { rootMargin: "200px 0px" }
    );
    obs.observe(videoEl);
  } else {
    applySource();
  }

  mobileMq.addEventListener("change", () => {
    if (loaded) applySource();
  });

  if (pauseBtn) {
    if (reducedMotion()) videoEl.pause();
    syncPauseButton();
    pauseBtn.addEventListener("click", () => {
      if (!loaded) applySource();
      if (videoEl.paused) {
        videoEl.play().catch(() => {});
      } else {
        videoEl.pause();
      }
      syncPauseButton();
    });
    videoEl.addEventListener("play", syncPauseButton);
    videoEl.addEventListener("pause", syncPauseButton);
  }
}

setupResponsiveVideo(document.getElementById("ai-prompt-video"));
setupResponsiveVideo(document.getElementById("demo-video"), document.getElementById("demo-video-pause"));

const navLinks = [...document.querySelectorAll('.nav__links .nav__link[href^="#"]')];
if (navLinks.length && "IntersectionObserver" in window) {
  const targetSections = navLinks
    .map((link) => {
      const id = link.getAttribute("href")?.slice(1);
      const section = id ? document.getElementById(id) : null;
      return section ? { id, link, section } : null;
    })
    .filter(Boolean);

  const setActiveNav = (activeId) => {
    for (const item of targetSections) {
      if (item.id === activeId) item.link.setAttribute("aria-current", "page");
      else item.link.removeAttribute("aria-current");
    }
  };

  const navObserver = new IntersectionObserver(
    (entries) => {
      const visible = entries.filter((entry) => entry.isIntersecting);
      if (!visible.length) return;
      visible.sort((a, b) => b.intersectionRatio - a.intersectionRatio);
      setActiveNav(visible[0].target.id);
    },
    { rootMargin: "-25% 0px -45% 0px", threshold: [0.1, 0.35, 0.6] }
  );

  for (const item of targetSections) navObserver.observe(item.section);
}
