/**
 * Gesture Guide dialog builder & search filter, extracted from main.js.
 */

import { labelToText } from "./classifier.js?v=23";
import {
  groupLabels,
  shapeFor,
  MOTION_LETTERS,
  DYNAMIC_SIGNS,
  TWO_HAND_SIGNS,
  CONFUSABLE,
  PHRASE_REASONS,
} from "./guide.js?v=23";
import { renderHand, hasDiagram, COLLISIONS } from "./handshape.js?v=23";

function flagEl(text, title) {
  const flag = document.createElement("span");
  flag.className = "guide-flag";
  flag.textContent = text;
  flag.title = title;
  return flag;
}

function calloutEl(title, text) {
  const box = document.createElement("div");
  box.className = "hand-callout";
  const strong = document.createElement("strong");
  strong.textContent = title;
  const span = document.createElement("span");
  span.textContent = text.replace(/\s+/g, " ").trim();
  box.append(strong, span);
  return box;
}

export class GestureGuideController {
  constructor({ container, searchInput, isCustom, onSelectTeach }) {
    this.container = container;
    this.searchInput = searchInput;
    this.isCustom = isCustom;
    this.onSelectTeach = onSelectTeach;
    this.groups = [];
  }

  build(labels) {
    this.groups = groupLabels(labels).map((group) => ({
      title: group.title,
      items: group.items.map((label) => ({
        label,
        text: labelToText(label),
        shape:
          shapeFor(label) ||
          (this.isCustom(label) ? "Custom call shortcut — personalized hand pose" : null),
        motion: MOTION_LETTERS.has(label) || DYNAMIC_SIGNS.has(label),
        twoHands: TWO_HAND_SIGNS.has(label),
        confusable: CONFUSABLE.has(label),
        reason: PHRASE_REASONS[label] || null,
      })),
    }));
    this.render(this.searchInput?.value || "");
  }

  #buildDetail(panel, item) {
    const diagram = document.createElement("div");
    diagram.className = "hand-figure";
    const svg = hasDiagram(item.label) ? renderHand(item.label) : null;
    if (svg) {
      diagram.append(svg);
    } else {
      const fallback = document.createElement("span");
      fallback.className = "hand-missing";
      fallback.textContent = "No diagram for this phrase yet";
      diagram.append(fallback);
    }

    const body = document.createElement("div");
    body.className = "hand-body";

    const how = document.createElement("p");
    how.className = "hand-how";
    how.textContent = item.shape || item.text;
    body.append(how);

    if (item.reason) {
      const why = document.createElement("p");
      why.className = "hand-why";
      why.textContent = item.reason;
      body.append(why);
    }

    const steps = document.createElement("ol");
    steps.className = "hand-steps";
    for (const line of [
      "Face your palm to the camera and form the shape above.",
      "Hold steady until the ring around the gesture closes.",
      item.label.length === 1
        ? "It joins the current word; pause to commit and auto-correct it."
        : "It is written as a whole phrase straight away.",
    ]) {
      const li = document.createElement("li");
      li.textContent = line;
      steps.append(li);
    }
    body.append(steps);

    if (item.motion) {
      body.append(
        calloutEl(
          "Motion sign",
          `${item.text} is drawn in the air — motion tracking detects the trajectory automatically after ~0.5s.`,
        ),
      );
    }

    const clash = COLLISIONS[item.label];
    if (clash) {
      body.append(
        calloutEl(
          `Looks like ${clash.with.join(", ")}`,
          `${clash.why} Switch the recognition mode to Letters or Words to rule out the other category.`,
        ),
      );
    }

    const teachBtn = document.createElement("button");
    teachBtn.type = "button";
    teachBtn.className = "btn btn-quiet btn-sm";
    teachBtn.style.marginTop = "10px";
    teachBtn.textContent = `Teach your hand “${item.text}”`;
    teachBtn.addEventListener("click", () => this.onSelectTeach(item));
    body.append(teachBtn);

    panel.append(diagram, body);
  }

  #row(item) {
    const row = document.createElement("div");
    row.className = "guide-item";

    const button = document.createElement("button");
    button.type = "button";
    button.className = "guide-trigger";
    button.setAttribute("aria-expanded", "false");

    const key = document.createElement("span");
    key.className = "guide-key";
    key.textContent = item.label.length === 1 ? item.label : item.text;

    const desc = document.createElement("span");
    desc.className = "guide-desc";
    desc.textContent = item.shape || item.text;
    if (item.twoHands) {
      desc.append(flagEl("2-hand", "Uses both hands moving together — tracked by the Sequence NN."));
    }
    if (item.motion) {
      desc.append(flagEl("motion", "Needs movement — held still it reads as another sign."));
    }
    if (item.confusable) {
      desc.append(flagEl("similar", "Differs from a nearby gesture by one finger."));
    }

    const chevron = document.createElement("span");
    chevron.className = "guide-chevron";
    chevron.setAttribute("aria-hidden", "true");
    chevron.textContent = "›";

    button.append(key, desc, chevron);

    const panel = document.createElement("div");
    panel.className = "guide-detail";
    panel.hidden = true;

    let built = false;
    button.addEventListener("click", () => {
      const open = !panel.hidden;
      for (const other of this.container.querySelectorAll(".guide-detail")) {
        other.hidden = true;
      }
      for (const other of this.container.querySelectorAll(".guide-trigger")) {
        other.setAttribute("aria-expanded", "false");
        other.classList.remove("open");
      }
      if (open) return;

      if (!built) {
        this.#buildDetail(panel, item);
        built = true;
      }
      panel.hidden = false;
      button.setAttribute("aria-expanded", "true");
      button.classList.add("open");
      panel.scrollIntoView({ block: "nearest", behavior: "smooth" });
    });

    row.append(button, panel);
    return row;
  }

  render(query = "") {
    const q = query.trim().toLowerCase();
    this.container.replaceChildren();
    let shown = 0;

    for (const group of this.groups) {
      const items = group.items.filter(
        (item) =>
          !q ||
          item.label.toLowerCase().includes(q) ||
          item.text.toLowerCase().includes(q) ||
          (item.shape && item.shape.toLowerCase().includes(q)),
      );
      if (!items.length) continue;
      shown += items.length;

      const section = document.createElement("section");
      section.className = "guide-group";
      const heading = document.createElement("h3");
      heading.textContent = `${group.title} · ${items.length}`;
      const list = document.createElement("div");
      list.className = "guide-list";

      for (const item of items) {
        list.append(this.#row(item));
      }
      section.append(heading, list);
      this.container.append(section);
    }

    if (!shown) {
      const empty = document.createElement("p");
      empty.className = "guide-none";
      empty.textContent = `Nothing matches “${query}”.`;
      this.container.append(empty);
    }
  }
}
