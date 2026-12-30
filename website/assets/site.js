"use strict";

if (navigator.clipboard && window.isSecureContext) {
  const status = document.querySelector("#copy-status");
  for (const button of document.querySelectorAll("[data-copy]")) {
    const source = document.getElementById(button.dataset.copy);
    button.hidden = false;
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(source.textContent);
        button.textContent = "Copied";
        status.textContent = "Copied to the clipboard.";
      } catch {
        // Leave the text selected so the reader can copy it with the keyboard.
        window.getSelection().selectAllChildren(source);
        button.textContent = "Selected";
        status.textContent = "Clipboard unavailable. The text is selected.";
      }
    });
  }
}

const race = document.querySelector("#race");
if (race) {
  const buttons = race.querySelectorAll("[data-show]");
  for (const button of buttons) {
    button.addEventListener("click", () => {
      race.dataset.mode = button.dataset.show;
      for (const other of buttons) other.setAttribute("aria-pressed", other === button);
    });
  }
  race.querySelector(".seg").hidden = false;
}

// Each curve was counted from the same 1,000 recorded searches.
async function setupSelection() {
  const panel = document.querySelector("#selection-controls");
  if (!panel) return;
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
      bar.className = "bar";
      const fill = document.createElement("span");
      fill.style.width = (100 * count) / n + "%";
      bar.append(fill);
      const cell = row.insertCell();
      cell.append(bar, String(count));
      if (key === "paired") row.className = "chosen";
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

// Keep the static table and result if the data cannot load.
setupSelection().catch(() => {});
