import { cache } from "react";
import { renderLectureMarkdown } from "./markdown";
import { MarkdownRepository } from "./markdown-repository";

export interface LectureContent {
  contentHtml: string;
  problems: number;
  solutions: number;
  /** Whether the page has anything hidden: solutions, answers or steps. */
  revealable: boolean;
}

const repositories = new Map<string, MarkdownRepository>();

function repository(course: string) {
  let found = repositories.get(course);
  if (!found) {
    found = new MarkdownRepository(`lectures/${course}`);
    repositories.set(course, found);
  }
  return found;
}

function count(html: string, pattern: RegExp) {
  return html.match(pattern)?.length ?? 0;
}

export const getLectureContent = cache(async (course: string, slug: string): Promise<LectureContent> => {
  const { content } = repository(course).read(slug);
  const contentHtml = await renderLectureMarkdown(content);
  const solutions = count(contentHtml, /<details class="lecture-solution"/g);
  return {
    contentHtml,
    problems: count(contentHtml, /class="lecture-card lecture-problem"/g),
    solutions,
    revealable: solutions > 0 || /data-answer=""|data-steps="/.test(contentHtml),
  };
});
