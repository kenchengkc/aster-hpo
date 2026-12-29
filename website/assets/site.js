"use strict";

const copyButton = document.querySelector("#copy-command");
const copyStatus = document.querySelector("#copy-status");
if (copyButton && navigator.clipboard && window.isSecureContext) {
  copyButton.hidden = false;
  copyButton.addEventListener("click", async () => {
    copyButton.textContent = "Copying…";
    copyButton.disabled = true;
    let timeout;
    try {
      await Promise.race([
        navigator.clipboard.writeText(
          document.querySelector("#install-command").textContent,
        ),
        new Promise((_, reject) => {
          timeout = setTimeout(
            () => reject(new Error("Clipboard unavailable")),
            1500,
          );
        }),
      ]);
      copyButton.textContent = "Copied";
      copyStatus.textContent = "Installation commands copied to clipboard.";
    } catch {
      copyButton.textContent = "Select text";
      copyStatus.textContent =
        "Clipboard unavailable. Select and copy the commands below.";
      const range = document.createRange();
      range.selectNodeContents(document.querySelector("#install-command"));
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
    } finally {
      clearTimeout(timeout);
      copyButton.disabled = false;
    }
  });
}

if ("IntersectionObserver" in window) {
  const links = [...document.querySelectorAll('nav a[href^="#"]')];
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        for (const link of links) {
          if (link.hash === `#${entry.target.id}`)
            link.setAttribute("aria-current", "location");
          else link.removeAttribute("aria-current");
        }
      }
    },
    { rootMargin: "-10% 0px -60% 0px" },
  );
  for (const link of links) observer.observe(document.querySelector(link.hash));
}

// Each curve was counted from the same 1,000 recorded searches.
async function setupSelection() {
  const panel = document.querySelector("#selection-controls");
  const noise = document.querySelector("#noise");
  const scenarios = document.querySelector("#scenarios");
  const gap = document.querySelector("#gap");
  const result = document.querySelector("#selection-result");
  const table = document.querySelector("#selection-rows");
  const names = {
    uniform: "Uniform",
    race: "Racing",
    mean: "Mean",
    paired: "Paired",
    pooled: "Pooled",
  };
  const notes = {
    near_ties: "Small differences in expected loss make the best candidate hard to identify.",
    shifted: "The optimum moves from 0 to 1.4, where noise is stronger.",
    heteroscedastic: "Candidates farther from the optimum have noisier losses.",
    heavy_tail: "Rare, large errors come from Student’s t noise with five degrees of freedom.",
    additive: "With shared scenarios, each candidate receives the same noise and it cancels in comparisons.",
  };
  const response = await fetch("/evidence/selection.json");
  if (!response.ok) return;
  const { cases, n } = await response.json();

  function render() {
    const slice = cases[noise.value + scenarios.value];
    const index = gap.valueAsNumber;
    const limit = (index / 1000).toFixed(3);
    const rows = [];
    for (const [key, name] of Object.entries(names)) {
      const { mean, misses } = slice[key];
      const count = misses[index];
      const row = document.createElement("tr");
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = name;
      row.append(heading);
      row.insertCell().textContent = mean.toFixed(5);
      const bar = document.createElement("div");
      bar.className = "selection-bar";
      const fill = document.createElement("span");
      fill.style.width = (100 * count) / n + "%";
      bar.append(fill);
      const cell = row.insertCell();
      cell.append(bar, String(count));
      if (key === "paired") row.className = "selected-policy";
      rows.push(row);
    }
    table.replaceChildren(...rows);
    document.querySelector("#model-note").textContent = notes[noise.value];
    document.querySelector("#gap-value").textContent = limit;
    gap.setAttribute("aria-valuetext", limit);
    const diff = slice.paired.misses[index] - slice.uniform.misses[index];
    const direction = diff > 0 ? "more" : "fewer";
    const total = n.toLocaleString("en-US");
    const times = Math.abs(diff) === 1 ? "time" : "times";
    result.textContent =
      diff === 0
        ? `Paired and uniform selection missed the target equally often (${slice.paired.misses[index]} of ${total}).`
        : `Paired selection missed the target ${Math.abs(diff)} ${direction} ${times} than uniform allocation in ${total} searches.`;
  }
  for (const control of [noise, scenarios, gap]) {
    control.addEventListener("input", render);
  }
  render();
  panel.hidden = false;
}

// Keep the static result and protocol available if the data cannot load.
setupSelection().catch(() => {});
