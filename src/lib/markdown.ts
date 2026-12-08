import { unified } from "unified";
import remarkParse from "remark-parse";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import remarkDirective from "remark-directive";
import remarkRehype from "remark-rehype";
import rehypeKatex from "rehype-katex";
import rehypeStarryNight from "rehype-starry-night";
import rehypeStringify from "rehype-stringify";
import type { Grammar } from "@wooorm/starry-night";
import python from "@wooorm/starry-night/source.python";
import pythonRegex from "@wooorm/starry-night/source.regexp.python";
import bibtex from "@wooorm/starry-night/text.bibtex";
import { lectureDirectives, lectureMarkup } from "./lecture-markup";
import reportMarkup from "./report-markup";

const notebookPython: Grammar = {
  ...python,
  patterns: [
    {
      begin: "^[ \\t]*(!)[ \\t]*([\\w./-]+)",
      beginCaptures: { 1: { name: "keyword.operator" }, 2: { name: "entity.name.function" } },
      end: "$",
    },
    ...python.patterns,
  ],
};

const pseudocode: Grammar = {
  scopeName: "source.pseudocode",
  names: ["pseudocode"],
  extensions: [],
  patterns: [
    { name: "comment.line", match: "(?:#|//).*" },
    { name: "string.quoted.double", begin: '"', end: '"' },
    { name: "keyword.control", match: "(?i)\\b(for each|for|loop|until|while|if|then|else|end|do|return|procedure|initialize|set|take action|observe)\\b" },
    { name: "keyword.operator", match: "\\p{Sm}|[*/^-]" },
    { name: "constant.numeric", match: "\\b\\d+(?:\\.\\d+)?\\b" },
    { name: "entity.name.function", match: "(?:[a-zA-Z_][a-zA-Z_0-9]*|\\p{L})\\p{M}*(?=\\()" },
  ],
};

const highlighting = {
  grammars: [notebookPython, pythonRegex, bibtex, pseudocode],
  plainText: ["text", "plaintext"],
};

const markdown = unified()
  .use(remarkParse)
  .use(remarkGfm)
  .use(remarkMath)
  .use(remarkRehype, { allowDangerousHtml: true })
  .use(rehypeKatex)
  .use(rehypeStarryNight, highlighting)
  .use(rehypeStringify, { allowDangerousHtml: true });

const postMarkdown = markdown().use(reportMarkup, { requireCaptions: false });
const reportMarkdown = markdown().use(reportMarkup);

// Lecture pages add directives for problems, solutions and step-by-step reveals.
const lectureMarkdown = unified()
  .use(remarkParse)
  .use(remarkGfm)
  .use(remarkMath)
  .use(remarkDirective)
  .use(lectureDirectives)
  .use(remarkRehype, { allowDangerousHtml: true })
  .use(rehypeKatex)
  .use(rehypeStarryNight, highlighting)
  .use(lectureMarkup)
  .use(rehypeStringify, { allowDangerousHtml: true });

export async function renderMarkdown(content: string): Promise<string> {
  return String(await postMarkdown.process(content));
}

export async function renderReportMarkdown(content: string): Promise<string> {
  return String(await reportMarkdown.process(content));
}

export async function renderLectureMarkdown(content: string): Promise<string> {
  return String(await lectureMarkdown.process(content));
}
