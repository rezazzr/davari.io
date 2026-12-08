import type { Metadata, Viewport } from "next";
import BabyFundContent from "@/components/BabyFundContent";
import { siteConfig } from "@/data/site-config";

export const metadata: Metadata = {
  title: "Baby Fund",
  description:
    "We're expecting! A little corner to share the news and, if you'd like to help, an easy way to send some love our way.",
  alternates: { canonical: "/baby" },
  icons: {
    icon: [
      { url: "/assets/img/milk_bottle.svg", type: "image/svg+xml" },
      { url: "/assets/img/milk_bottle_512.png", type: "image/png", sizes: "512x512" },
    ],
    apple: [{ url: "/assets/img/milk_bottle_180.png", sizes: "180x180" }],
    shortcut: ["/assets/img/milk_bottle_512.png"],
  },
  appleWebApp: { title: "Baby Fund" },
  openGraph: {
    type: "website",
    locale: "en_US",
    url: "/baby",
    siteName: siteConfig.title,
    title: "Baby Fund | Reza Davari",
    description:
      "We're expecting! Share the news and, if you'd like, chip in to the baby fund.",
    images: [
      {
        url: "/assets/img/baby/share-card.png",
        width: 1200,
        height: 630,
        type: "image/png",
        alt: "We're expecting! Baby Davari, due the end of August.",
      },
      {
        url: "/assets/img/baby/share-card-square.png",
        width: 1200,
        height: 1200,
        type: "image/png",
        alt: "We're expecting! Baby Davari, due the end of August.",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    creator: `@${siteConfig.social.twitter}`,
    title: "Baby Fund | Reza Davari",
    description:
      "We're expecting! Share the news and, if you'd like, chip in to the baby fund.",
    images: [
      {
        url: "/assets/img/baby/share-card.png",
        alt: "We're expecting! Baby Davari, due the end of August.",
      },
    ],
  },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#f3f0fb" },
    { media: "(prefers-color-scheme: dark)", color: "#1e293b" },
  ],
};

export default function BabyFundPage() {
  return <BabyFundContent />;
}
