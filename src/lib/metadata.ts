import type { Metadata } from "next";
import { siteConfig } from "@/data/site-config";

interface PageMetadataOptions {
  title: string;
  description: string;
  path: string;
  ogTitle?: string;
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
