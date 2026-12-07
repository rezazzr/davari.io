import { readFile } from "node:fs/promises";
import path from "node:path";
import { cache } from "react";
import matter from "gray-matter";
import Link from "next/link";
import { notFound } from "next/navigation";
import MarkdownArticle from "@/components/MarkdownArticle";
import ArticleReader from "@/components/ArticleReader";
import Image from "next/image";
import { projects } from "@/data/projects";
import { renderReportMarkdown } from "@/lib/markdown";
import { createPageMetadata } from "@/lib/metadata";

export const dynamicParams = false;

export function generateStaticParams() {
  return projects.map(({ reportSlug }) => ({ slug: reportSlug }));
}

const getReport = cache(async (slug: string) => {
  if (!projects.some(({ reportSlug }) => reportSlug === slug)) notFound();

  const file = path.join(process.cwd(), "src/content/reports", `${slug}.md`);
  const { content, data: { title, description } } = matter(await readFile(file, "utf8"));
  if (typeof title !== "string" || typeof description !== "string") {
    throw new Error(`Missing title or description in ${slug}.md`);
  }
  return { title, description, content };
});

type ReportPageProps = { params: Promise<{ slug: string }> };

export async function generateMetadata({ params }: ReportPageProps) {
  const { slug } = await params;
  const { title, description } = await getReport(slug);
  return createPageMetadata({ title, description, path: `/projects/${slug}` });
}

export default async function ProjectReportPage({ params }: ReportPageProps) {
  const { slug } = await params;
  const { title, description, content } = await getReport(slug);
  return (
    <ArticleReader key={slug}>
      <MarkdownArticle title={title} lead={description} contentHtml={await renderReportMarkdown(content)}
        invitation={slug === "neural-turing-machines" && (
          <a className="figure-invitation" href="#figure-4">
            <Image src="/assets/img/reports/neural-turing-machines/figure-04.webp" alt="" width={100} height={75} loading="lazy" />
            Inspect the copy task
          </a>
        )}>
        <Link className="mt-3 inline-block text-sm text-primary hover:underline" href="/projects">
          All projects
        </Link>
      </MarkdownArticle>
    </ArticleReader>
  );
}
