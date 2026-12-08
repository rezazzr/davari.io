import type { Element, ElementContent, Root as HastRoot, RootContent as HastContent } from "hast";
import type { Root as MdastRoot, RootContent, Paragraph, PhrasingContent, Text } from "mdast";
import type { ContainerDirective, LeafDirective, TextDirective } from "mdast-util-directive";

/*
 * Lecture pages are written in Markdown with a few directives:
 *   :::problem[Title]   :::solution[Title]   :::block[Title]   :::steps   :::aside   :::figures
 *   ::figure[Caption]{src width height alt href}   ::step
 *   :answer[...]   :step
 * The remark plugin turns them into semantic HTML. The rehype plugin numbers the steps.
 */

type Directive = ContainerDirective | LeafDirective | TextDirective;
type Node = RootContent | MdastRoot;
type Custom = { type: string; data?: Record<string, unknown>; children?: unknown[] };

const containers = new Set(["problem", "solution", "block", "steps", "aside", "figures", "answer"]);

function isDirective(node: Node): node is Directive {
  return node.type === "containerDirective" || node.type === "leafDirective" || node.type === "textDirective";
}

function element(tagName: string, properties: Record<string, unknown>, children: unknown[] = []): Custom {
  return { type: "lectureElement", data: { hName: tagName, hProperties: properties }, children };
}

function text(value: string): Text {
  return { type: "text", value };
}

function takeLabel(node: ContainerDirective): PhrasingContent[] | undefined {
  const first = node.children[0] as Paragraph | undefined;
  if (first?.type === "paragraph" && first.data && (first.data as { directiveLabel?: boolean }).directiveLabel) {
    node.children.shift();
    return first.children;
  }
  return undefined;
}

function place(parent: { children: unknown[] }, index: number, replacement: unknown) {
  parent.children[index] = replacement;
}

function where(node: Directive): string {
  const start = node.position?.start;
  return start ? ` at line ${start.line}` : "";
}

/**
 * Long inline formulas such as {(1, 1), (1, 2), ...} cannot wrap on a phone. Allow a line
 * break after each comma that sits outside parentheses, brackets and TeX groups.
 */
export function breakableMath(tex: string): string {
  if (tex.length < 32) return tex;
  let out = "";
  let parens = 0;
  let groups = 0;
  for (let i = 0; i < tex.length; i++) {
    const c = tex[i];
    if (c === "\\") {
      out += tex.slice(i, i + 2);
      i++;
      continue;
    }
    if (c === "{") groups++;
    else if (c === "}") groups--;
    else if (c === "(" || c === "[") parens++;
    else if (c === ")" || c === "]") parens--;
    out += c;
    if (c === "," && parens === 0 && groups === 0) out += "\\allowbreak ";
  }
  return out;
}

export function lectureDirectives() {
  return (tree: MdastRoot) => {
    let cards = 0;
    let figures = 0;

    function card(node: ContainerDirective, kind: "problem" | "block", fallback: string) {
      const label = takeLabel(node);
      const id = `${kind}-${++cards}`;
      const title = label ?? (fallback ? [text(fallback)] : undefined);
      // `{#name}` gives a card a stable anchor for in-page references.
      const anchor = node.attributes?.id;
      return element(
        "section",
        {
          className: ["lecture-card", `lecture-${kind}`],
          ...(anchor ? { id: anchor } : {}),
          ...(title ? { ariaLabelledBy: `${id}-title` } : {}),
        },
        [
          ...(title ? [element("p", { className: ["lecture-card-title"], id: `${id}-title` }, title)] : []),
          element("div", { className: ["lecture-card-body"] }, node.children),
        ]
      );
    }

    function convert(node: Directive): unknown {
      if (node.type === "textDirective") {
        if (node.name === "step") return element("span", { dataStepMarker: "" });
        if (node.name === "answer") {
          return element("span", { className: ["lecture-answer"], dataAnswer: "" }, [
            element("span", { className: ["lecture-answer-body"] }, node.children),
            element("button", { type: "button", className: ["lecture-answer-toggle"], hidden: true, ariaExpanded: "true" }, [
              text("Hide answer"),
            ]),
          ]);
        }
        // Prose such as "Proof:Assume" parses as a directive; keep it as written.
        const label = node.children.length ? [text("["), ...node.children, text("]")] : [];
        return element("span", {}, [text(`:${node.name}`), ...label]);
      }
      if (node.type === "leafDirective") {
        if (node.name === "step") return element("div", { dataStepMarker: "" });
        if (node.name === "figure") return figure(node);
        throw new Error(`Unknown lecture directive ::${node.name}${where(node)}`);
      }
      if (!containers.has(node.name)) throw new Error(`Unknown lecture directive :::${node.name}${where(node)}`);
      switch (node.name) {
        case "problem":
          return card(node, "problem", "Problem");
        case "block":
          return card(node, "block", "");
        case "solution": {
          const label = takeLabel(node) ?? [text("Solution")];
          return element("details", { className: ["lecture-solution"] }, [
            element("summary", {}, [
              element("span", { className: ["lecture-solution-title"] }, label),
              element("span", { className: ["lecture-solution-hint"], ariaHidden: "true" }),
            ]),
            element("div", { className: ["lecture-solution-body"] }, node.children),
          ]);
        }
        case "steps":
          return element("div", { className: ["lecture-steps"], dataSteps: "" }, node.children);
        case "aside":
          return element("aside", { className: ["lecture-aside"] }, node.children);
        case "figures":
          return element("div", { className: ["lecture-figures"] }, node.children);
        case "answer":
          return element("div", { className: ["lecture-answer", "lecture-answer-block"], dataAnswer: "" }, [
            element("div", { className: ["lecture-answer-body"] }, node.children),
            element("button", { type: "button", className: ["lecture-answer-toggle"], hidden: true, ariaExpanded: "true" }, [
              text("Hide answer"),
            ]),
          ]);
      }
      return node;
    }

    function figure(node: LeafDirective) {
      const { src, width, height, alt = "", href } = node.attributes ?? {};
      if (!src || !width || !height) throw new Error(`::figure needs src, width and height${where(node)}`);
      const captioned = node.children.length > 0;
      const image = {
        type: "image",
        url: src,
        alt,
        data: { hProperties: { width, height, loading: "lazy", decoding: "async", className: ["lecture-figure-img"] } },
      };
      const id = captioned && !href ? `figure-${++figures}` : undefined;
      return element("figure", { className: ["lecture-figure"], ...(id ? { id } : {}) }, [
        { type: "link", url: href || src, children: [image] },
        ...(captioned ? [element("figcaption", {}, node.children)] : []),
      ]);
    }

    function walk(parent: { children?: unknown[] }) {
      const children = parent.children as Node[] | undefined;
      if (!children) return;
      children.forEach((child, index) => {
        walk(child as { children?: unknown[] });
        if (child.type === "inlineMath") {
          // remark-math also keeps the formula in the node's precomputed HTML children.
          child.value = breakableMath(child.value);
          const html = (child.data as { hChildren?: { type: string; value?: string }[] } | undefined)?.hChildren;
          if (html?.[0]?.type === "text") html[0].value = child.value;
        }
        if (isDirective(child)) place(parent as { children: unknown[] }, index, convert(child));
      });
    }

    walk(tree as { children: unknown[] });
  };
}

// ---------------------------------------------------------------------------
// Steps

function isElement(node: unknown): node is Element {
  return typeof node === "object" && node !== null && (node as Element).type === "element";
}

function isMarker(node: unknown): boolean {
  return isElement(node) && node.properties.dataStepMarker !== undefined;
}

function elements(node: Element) {
  return node.children.filter(isElement);
}

function plain(node: ElementContent | HastContent): string {
  if (node.type === "text") return node.value;
  if (node.type === "element") return node.children.map(plain).join("");
  return "";
}

/** Whether the first visible content of a unit is a step marker. */
function leadingMarker(node: Element): Element | undefined {
  for (const child of node.children) {
    if (isMarker(child)) return child as Element;
    if (child.type === "text") {
      if (child.value.trim()) return undefined;
      continue;
    }
    if (isElement(child)) {
      const found = leadingMarker(child);
      if (found || plain(child).trim()) return found;
    }
  }
  return undefined;
}

function removeNode(root: Element, target: Element): boolean {
  const at = root.children.indexOf(target);
  if (at >= 0) {
    root.children.splice(at, 1);
    return true;
  }
  return elements(root).some(child => removeNode(child, target));
}

/** Later markers inside a unit reveal the rest of their line, such as an answer after a prompt. */
function splitInline(node: Element, step: number): number {
  for (let i = 0; i < node.children.length; i++) {
    const child = node.children[i];
    if (isMarker(child)) {
      step++;
      const rest = node.children.splice(i + 1);
      node.children.splice(i, 1, { type: "element", tagName: "span", properties: { dataStep: step }, children: rest });
      return splitInline(node.children[i] as Element, step);
    }
    if (isElement(child)) step = splitInline(child, step);
  }
  return step;
}

function assignUnit(unit: Element, step: number): number {
  const marker = leadingMarker(unit);
  if (marker) {
    step++;
    removeNode(unit, marker);
  }
  unit.properties.dataStep = step;
  return splitInline(unit, step);
}

function codeLines(pre: Element, step: number): number {
  const code = elements(pre)[0];
  const meta = typeof code?.data?.meta === "string" ? /steps="?([\d,\s-]+)"?/.exec(code.data.meta) : null;
  if (!code || !meta) {
    pre.properties.dataStep = step;
    return step;
  }
  const starts = new Set<number>();
  for (const part of meta[1].split(",")) {
    const [from, to = from] = part.trim().split("-").map(Number);
    for (let n = from; n <= to; n++) starts.add(n);
  }
  pre.properties.dataStep = step;
  let line = 1;
  let current = starts.has(1) ? ++step : step;
  const lineStep = new Map<number, number>([[1, current]]);
  const split = (children: ElementContent[]): ElementContent[] =>
    children.flatMap((child): ElementContent[] => {
      if (child.type === "element") {
        child.children = split(child.children);
        return [child];
      }
      if (child.type !== "text") return [child];
      const pieces = child.value.split("\n");
      return pieces.flatMap((value, k): ElementContent[] => {
        const out: ElementContent[] = [];
        const ending = k < pieces.length - 1 ? "\n" : "";
        if (value || ending) {
          out.push({ type: "element", tagName: "span", properties: { dataStep: lineStep.get(line) ?? current }, children: [{ type: "text", value: value + ending }] });
        }
        if (ending) {
          line++;
          if (starts.has(line)) current = ++step;
          lineStep.set(line, current);
        }
        return out;
      });
    });
  code.children = split(code.children);
  return step;
}

/**
 * `mark="4-5,7"` on a code fence draws a box around each range of lines, starting at the
 * range's least indented column, like the scope boxes on the slides.
 */
function markLines(pre: Element) {
  const code = elements(pre)[0];
  const meta = typeof code?.data?.meta === "string" ? /mark="?([\d,\s-]+)"?/.exec(code.data.meta) : null;
  if (!code || !meta) return;
  const lines = plain(code).replace(/\n$/, "").split("\n");
  const boxes: Element[] = meta[1].split(",").map(part => {
    const [from, to = from] = part.trim().split("-").map(Number);
    const range = lines.slice(from - 1, to).filter(line => line.trim());
    if (!(from >= 1 && to >= from && to <= lines.length && range.length)) {
      throw new Error(`mark="${meta[1]}" does not fit the ${lines.length} lines of its code block`);
    }
    const column = Math.min(...range.map(line => line.length - line.trimStart().length));
    const width = Math.max(...range.map(line => line.trimEnd().length)) - column;
    return {
      type: "element",
      tagName: "span",
      properties: {
        className: ["lecture-code-mark"],
        ariaHidden: "true",
        style: `--line:${from - 1};--lines:${to - from + 1};--column:${column};--width:${width}`,
      },
      children: [],
    };
  });
  const className = Array.isArray(pre.properties.className) ? pre.properties.className : [];
  pre.properties.className = [...className, "lecture-code-marked"];
  pre.children.push(...boxes);
}

function controls(kind: "code" | "content"): Element {
  const button = (action: string, label: string): Element => ({
    type: "element",
    tagName: "button",
    properties: { type: "button", dataStepAction: action },
    children: [{ type: "text", value: label }],
  });
  return {
    type: "element",
    tagName: "div",
    properties: { className: ["lecture-step-controls"], dataStepControls: "", hidden: true },
    children: [
      button("previous", "Back"),
      button("next", kind === "code" ? "Run next line" : "Next step"),
      button("all", "Show all"),
      { type: "element", tagName: "span", properties: { className: ["lecture-step-status"], role: "status" }, children: [] },
    ],
  };
}

function tableIn(node: Element): Element | undefined {
  const inner = elements(node);
  const isWrapper = String(node.properties.className ?? "").includes("lecture-table");
  return isWrapper && inner.length === 1 && inner[0].tagName === "table" ? inner[0] : undefined;
}

function numberSteps(container: Element) {
  let step = 1;
  const children = container.children;
  for (let i = 0; i < children.length; i++) {
    const child = children[i];
    if (!isElement(child)) continue;
    if (isMarker(child)) {
      // ::step on its own line: the next block starts a new step.
      children.splice(i--, 1);
      step++;
      continue;
    }
    const table = child.tagName === "table" ? child : tableIn(child);
    if (child.tagName === "ol" || child.tagName === "ul") {
      for (const item of elements(child)) step = assignUnit(item, step);
    } else if (table) {
      for (const section of elements(table)) {
        for (const row of elements(section)) step = assignUnit(row, step);
      }
    } else if (child.tagName === "pre") {
      step = codeLines(child, step);
    } else {
      step = assignUnit(child, step);
    }
  }
  const onlyCode = elements(container).every(child => child.tagName === "pre");
  container.properties.dataSteps = step;
  // Controls sit above the content so they stay put while steps appear below them.
  container.children.unshift(controls(onlyCode ? "code" : "content"));
}

function slug(value: string): string {
  return (
    value
      .toLowerCase()
      .replace(/[^\p{L}\p{N}\s-]/gu, "")
      .trim()
      .replace(/\s+/g, "-")
      .replace(/-+/g, "-")
      .replace(/^-|-$/g, "") || "section"
  );
}

export function lectureMarkup() {
  return (tree: HastRoot) => {
    // Repeated headings get numbered ids that never collide with another heading's own id.
    const natural = new Set<string>();
    const used = new Set<string>();
    const collect = (node: HastRoot | Element) => {
      for (const child of elements(node as Element)) {
        if (/^h[2-4]$/.test(child.tagName) && !child.properties.id) natural.add(slug(plain(child)));
        else if (child.properties.id) used.add(String(child.properties.id));
        collect(child);
      }
    };
    collect(tree);

    function uniqueId(base: string) {
      let id = base;
      for (let n = 2; used.has(id) || (id !== base && natural.has(id)); n++) id = `${base}-${n}`;
      used.add(id);
      return id;
    }

    function visit(parent: HastRoot | Element, insideSteps: boolean) {
      for (let i = 0; i < parent.children.length; i++) {
        const node = parent.children[i];
        if (!isElement(node)) continue;
        if (/^h[2-4]$/.test(node.tagName) && !node.properties.id) {
          node.properties.id = uniqueId(slug(plain(node)));
        }
        if (node.tagName === "table") {
          const head = elements(node).find(el => el.tagName === "thead");
          if (head && !plain(head).trim()) node.children = node.children.filter(child => child !== head);
          if (!(isElement(parent) && parent.properties.className?.toString().includes("lecture-table"))) {
            // Wide tables scroll inside this wrapper on small screens.
            parent.children[i] = {
              type: "element",
              tagName: "div",
              properties: { className: ["lecture-table"] },
              children: [node],
            };
          }
        }
        if (node.tagName === "pre") markLines(node);
        const stepped = node.tagName === "pre" && /steps=/.test(String(elements(node)[0]?.data?.meta ?? ""));
        if (stepped && !insideSteps) {
          const wrapper: Element = { type: "element", tagName: "div", properties: { className: ["lecture-steps"], dataSteps: "" }, children: [node] };
          parent.children[i] = wrapper;
          numberSteps(wrapper);
          continue;
        }
        const isSteps = node.properties.dataSteps !== undefined;
        visit(node, insideSteps || isSteps);
        if (isSteps) numberSteps(node);
      }
    }

    visit(tree, false);
  };
}
