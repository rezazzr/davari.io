import assert from "node:assert/strict";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { test } from "node:test";
import matter from "gray-matter";
import katex from "katex";
import { unified } from "unified";
import remarkParse from "remark-parse";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import remarkDirective from "remark-directive";

const root = path.resolve(import.meta.dirname, "..");
const contentDir = path.join(root, "src/content/lectures");
const parser = unified().use(remarkParse).use(remarkGfm).use(remarkMath).use(remarkDirective);
const containers = new Set(["problem", "solution", "block", "steps", "aside", "figures", "answer"]);
const leaves = new Set(["figure", "step"]);

const lectures = readdirSync(contentDir).flatMap(course =>
  readdirSync(path.join(contentDir, course))
    .filter(file => file.endsWith(".md"))
    .map(file => `${course}/${file}`)
);

function walk(node, visit, ancestors = []) {
  visit(node, ancestors);
  for (const child of node.children ?? []) walk(child, visit, [...ancestors, node]);
}

let offset = 0;
function line(node) {
  return node.position ? `line ${node.position.start.line + offset}` : "unknown line";
}

test("lecture pages exist for both courses", () => {
  assert.equal(lectures.filter(file => file.startsWith("comp335/")).length, 13);
  assert.equal(lectures.filter(file => file.startsWith("comp5361/")).length, 10);
});

for (const file of lectures) {
  test(`${file} uses valid math, directives and figures`, () => {
    const raw = readFileSync(path.join(contentDir, file), "utf8");
    const { content, data } = matter(raw);
    offset = raw.split("\n").length - content.split("\n").length;
    const tree = parser.parse(content);
    const problems = [];
    for (const entry of data.corrections ?? []) {
      const valid = typeof entry === "string"
        ? /\s(→|->)\s/.test(entry)
        : typeof entry?.from === "string" && typeof entry?.to === "string";
      if (!valid) problems.push(`front matter: a correction needs "slide wording → page wording": ${JSON.stringify(entry)}`);
    }
    const anchors = new Set();
    const fragments = [];
    walk(tree, (node, ancestors) => {
      const id = node.attributes?.id;
      if (id) {
        if (node.type !== "containerDirective" || !["problem", "block"].includes(node.name)) {
          problems.push(`${line(node)}: only :::problem and :::block take an {#id}`);
        } else if (anchors.has(id)) {
          problems.push(`${line(node)}: duplicate anchor #${id}`);
        }
        anchors.add(id);
      }
      if (node.type === "link" && node.url.startsWith("#")) fragments.push(node);
      if (node.type === "inlineMath" || node.type === "math") {
        try {
          katex.renderToString(node.value, { displayMode: node.type === "math", throwOnError: true, strict: "error" });
        } catch (error) {
          problems.push(`${line(node)}: ${error.message}`);
        }
      }
      if (node.type === "containerDirective" && !containers.has(node.name)) problems.push(`${line(node)}: unknown :::${node.name}`);
      if (node.type === "leafDirective" && !leaves.has(node.name)) problems.push(`${line(node)}: unknown ::${node.name}`);
      if (node.type === "leafDirective" && node.name === "figure") {
        const { src = "", width, height, alt } = node.attributes ?? {};
        if (!existsSync(path.join(root, "public", src))) problems.push(`${line(node)}: missing figure ${src}`);
        if (!Number(width) || !Number(height)) problems.push(`${line(node)}: figure needs width and height`);
        if (!alt?.trim()) problems.push(`${line(node)}: figure needs alt text`);
      }
      const mark = node.type === "code" ? /mark="?([\d,\s-]+)"?/.exec(node.meta ?? "") : null;
      if (mark) {
        const lines = node.value.split("\n");
        for (const part of mark[1].split(",")) {
          const [from, to = from] = part.trim().split("-").map(Number);
          const range = lines.slice(from - 1, to);
          if (!(from >= 1 && to >= from && to <= lines.length && range.some(text => text.trim()))) {
            problems.push(`${line(node)}: mark range ${part.trim()} is outside the ${lines.length} lines of the code`);
          }
          if (range.some(text => text.includes("\t"))) problems.push(`${line(node)}: marked lines must indent with spaces`);
        }
        if (/steps=/.test(node.meta)) problems.push(`${line(node)}: a code block takes mark or steps, not both`);
      }
      if (node.type === "containerDirective" && node.name === "steps") {
        let markers = 0;
        walk(node, child => {
          if (child.name === "step" || (child.type === "code" && /steps=/.test(child.meta ?? ""))) markers++;
        });
        if (!markers) problems.push(`${line(node)}: :::steps without any step`);
      }
      if (node.type === "textDirective" && node.name === "answer" && ancestors.some(a => a.name === "steps")) {
        problems.push(`${line(node)}: use :step instead of :answer inside :::steps`);
      }
    });
    for (const link of fragments) {
      if (!anchors.has(link.url.slice(1))) problems.push(`${line(link)}: ${link.url} needs a card with {${link.url}}`);
    }
    assert.deepEqual(problems, []);
  });
}
