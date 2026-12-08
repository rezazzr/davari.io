import type { Metadata } from "next";
import { siteConfig } from "@/data/site-config";
import { siteAssets } from "./routes";

interface PageMetadataOptions {
  title: string;
  description: string;
  path: string;
  ogTitle?: string;
}

interface ArticleMetadataOptions extends PageMetadataOptions {
  publishedTime: string;
  tags?: string[];
}

export function createPageMetadata({
  title,
  description,
  path,
  ogTitle,
}: PageMetadataOptions): Metadata {
  return {
    title,
    description,
    alternates: { canonical: path },
    openGraph: {
      title: `${ogTitle ?? title} | ${siteConfig.title}`,
      description,
      url: path,
    },
  };
}

export function createArticleMetadata({
  publishedTime,
  tags,
  ...options
}: ArticleMetadataOptions): Metadata {
  const metadata = createPageMetadata(options);
  const title = `${options.ogTitle ?? options.title} | ${siteConfig.title}`;
  const image = {
    url: siteAssets.portraitSocial,
    width: 320,
    height: 320,
    alt: options.title,
  };

  return {
    ...metadata,
    openGraph: {
      ...metadata.openGraph,
      title,
      type: "article",
      publishedTime,
      tags,
      images: [image],
    },
    twitter: {
      card: "summary_large_image",
      title: options.title,
      description: options.description,
      images: [siteAssets.portraitSocial],
    },
  };
}
