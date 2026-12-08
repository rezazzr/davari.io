import type { ReactNode } from "react";
import ArticleReader from "./ArticleReader";
import MarkdownArticle from "./MarkdownArticle";

interface ArticlePageProps {
  title: string;
  contentHtml: string;
  children?: ReactNode;
  lead?: string;
  invitation?: ReactNode;
  blog?: boolean;
}

export default function ArticlePage({
  children,
  blog = false,
  ...article
}: ArticlePageProps) {
  return (
    <ArticleReader blog={blog}>
      <MarkdownArticle {...article}>{children}</MarkdownArticle>
    </ArticleReader>
  );
}
