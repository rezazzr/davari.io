import type { Element, ElementContent, Root } from "hast";

function elements(node: Element) {
  return node.children.filter((child): child is Element => child.type === "element");
}

function plainText(node: ElementContent): string {
  return node.type === "text" ? node.value : node.type === "element" ? node.children.map(plainText).join("") : "";
}

function highlightLine(code: Element, selected: number) {
  let line = 1;
  const mark = (children: ElementContent[]): ElementContent[] => children.flatMap((child): ElementContent[] => {
    if (child.type === "element") child.children = mark(child.children);
    if (child.type !== "text") return [child];
    return child.value.split("\n").flatMap((value, i): ElementContent[] => {
      const parts: ElementContent[] = [];
      if (i) {
        line++;
        parts.push({ type: "text", value: "\n" });
      }
      if (value) {
        const text = { type: "text", value } as const;
        parts.push(line === selected ? { type: "element", tagName: "mark", properties: {}, children: [text] } : text);
      }
      return parts;
    });
  });
  code.children = mark(code.children);
  if (selected < 1 || selected >= line) throw new Error(`Invalid focus line ${selected} in report code fence`);
}

export default function reportMarkup({ requireCaptions = true }: { requireCaptions?: boolean } = {}) {
  return (tree: Root) => {
    for (const [i, node] of tree.children.entries()) {
      if (node.type !== "element") continue;
      if (node.tagName === "pre") {
        const code = elements(node)[0];
        const focus = typeof code?.data?.meta === "string" && /^focus=(\d+)$/.exec(code.data.meta);
        if (focus) highlightLine(code, Number(focus[1]));
      }
      if (node.tagName !== "table") continue;
      // A standalone bold label immediately before a GFM table is its caption.
      let prev = i - 1;
      while (prev >= 0 && tree.children[prev].type === "text") prev--;
      const label = tree.children[prev];
      const strong = label?.type === "element" && label.tagName === "p" && label.children.length === 1 && label.children[0];
      if (strong && strong.type === "element" && strong.tagName === "strong") {
        tree.children[prev] = { type: "text", value: "" };
        node.children.unshift({ type: "element", tagName: "caption", properties: {}, children: strong.children });
      } else if (requireCaptions) {
        throw new Error("Report tables require a standalone bold caption directly above the table");
      }
      const headers: string[] = [];
      for (const section of elements(node).filter(el => el.tagName === "thead" || el.tagName === "tbody")) {
        for (const row of elements(section)) {
          for (const [column, cell] of elements(row).entries()) {
            if (section.tagName === "thead") {
              cell.properties.scope = "col";
              headers[column] = plainText(cell);
            } else {
              const first = cell.children[0];
              if (cell.children.length === 1 && first?.type === "element" && first.tagName === "strong") {
                cell.tagName = "th";
                cell.properties.scope = "row";
                cell.children = first.children;
              } else {
                cell.properties.dataLabel = headers[column];
              }
            }
          }
        }
      }
    }
  };
}
