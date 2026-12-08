import type { ReactNode } from "react";
import "katex/dist/katex.min.css";
import { extractTableOfContents, type TocItem } from "@/lib/toc";

function TableOfContents({ items, responsive }: { items: TocItem[]; responsive: boolean }) {
  if (items.length === 0) return null;

  const renderToc = (entries: TocItem[], depth = 0) => (
    <ul className={depth === 0 ? "space-y-2" : "space-y-1 ml-4"}>
      {entries.map((entry) => (
        <li key={entry.id}>
          <a href={`#${entry.id}`} className="text-sm text-primary hover:underline">
            {entry.title}
          </a>
          {entry.children.length > 0 && renderToc(entry.children, depth + 1)}
        </li>
      ))}
    </ul>
  );

  if (responsive) {
    const count = (entries: TocItem[]): number => entries.reduce((n, item) => n + 1 + count(item.children), 0);
    return (
      <nav aria-label="Table of Contents" className="mb-8 rounded-lg border border-black/10 bg-black/2 p-4 dark:border-white/10 dark:bg-white/5">
        <details className="report-contents" open>
          <summary className="cursor-pointer font-semibold">Contents ({count(items)} sections)</summary>
          <div className="mt-3">{renderToc(items)}</div>
        </details>
      </nav>
    );
  }
  return (
    <nav aria-label="Table of Contents" className="mb-8 rounded-lg border border-black/10 dark:border-white/10 bg-black/2 dark:bg-white/5 p-4">
      <h2 className="text-sm font-semibold text-text-muted uppercase tracking-wider mb-3">
        Table of Contents
      </h2>
      {renderToc(items)}
    </nav>
  );
}

interface MarkdownArticleProps {
  title: string;
  contentHtml: string;
  children?: ReactNode;
  lead?: string;
  invitation?: ReactNode;
  eyebrow?: ReactNode;
}

export default function MarkdownArticle({ title, contentHtml, children, lead, invitation, eyebrow }: MarkdownArticleProps) {
  const { html, toc } = extractTableOfContents(contentHtml);
  const [opening, body] = html.split("<!-- contents -->");

  return (
    <article>
      <header className="mb-8">
        {eyebrow}
        <h1 className="text-3xl font-bold">{title}</h1>
        {children}
        {lead && body === undefined && (
          <div className="mt-4 flex flex-wrap items-center gap-2 sm:flex-nowrap sm:gap-6">
            <p className="border-l-4 border-primary/40 pl-4">{lead}</p>
            {invitation}
          </div>
        )}
      </header>
      {body !== undefined && <div className="prose mb-6 max-w-none dark:prose-invert" dangerouslySetInnerHTML={{ __html: opening }} />}
      <TableOfContents items={toc} responsive={lead !== undefined} />
      <div
        className="prose dark:prose-invert max-w-none [&_a]:text-primary [&_blockquote]:border-primary/30 [&_code]:rounded [&_code]:bg-slate-100 dark:[&_code]:bg-slate-800 [&_code]:text-slate-900 dark:[&_code]:text-slate-100 [&_code]:px-1 [&_code]:py-0.5 [&_code]:text-sm [&_img]:block [&_img]:mx-auto [&_img]:max-w-full [&_img]:h-auto [&_img]:rounded-lg [&_pre]:overflow-x-auto [&_pre]:rounded-lg [&_pre]:bg-slate-100 dark:[&_pre]:bg-slate-900 [&_pre]:text-slate-900 dark:[&_pre]:text-slate-100 [&_pre]:p-4 [&_table]:w-full [&_td]:border [&_td]:border-black/10 dark:[&_td]:border-white/10 [&_td]:px-3 [&_td]:py-2 [&_th]:border [&_th]:border-black/10 dark:[&_th]:border-white/10 [&_th]:bg-black/3 dark:[&_th]:bg-white/5 [&_th]:px-3 [&_th]:py-2"
        dangerouslySetInnerHTML={{ __html: body ?? opening }}
      />
    </article>
  );
}
