import { cache } from "react";
import { renderReportMarkdown } from "./markdown";
import { MarkdownRepository } from "./markdown-repository";

export interface Report {
  slug: string;
  title: string;
  description: string;
  contentHtml: string;
}

const reports = new MarkdownRepository("reports");

export const getReportBySlug = cache(async (slug: string): Promise<Report> => {
  const { data, content } = reports.read(slug);
  if (typeof data.title !== "string" || typeof data.description !== "string") {
    throw new Error(`Report "${slug}" is missing a title or description`);
  }

  return {
    slug,
    title: data.title,
    description: data.description,
    contentHtml: await renderReportMarkdown(content),
  };
});
