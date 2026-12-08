import type { Metadata } from "next";
import { Inter, Roboto_Mono } from "next/font/google";
import "./globals.css";
import Sidebar from "@/components/Sidebar";
import MobileHeader from "@/components/MobileHeader";
import MobileSubtitle from "@/components/MobileSubtitle";
import Footer from "@/components/Footer";
import ScrollToTop from "@/components/ScrollToTop";
import PageTransition from "@/components/PageTransition";
import { siteConfig } from "@/data/site-config";
import SiteRuntime from "@/components/SiteRuntime";
import { routes, siteAssets } from "@/lib/routes";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
  preload: true,
});

const robotoMono = Roboto_Mono({
  variable: "--font-roboto-mono",
  subsets: ["latin"],
  display: "swap",
  preload: true,
});

export const metadata: Metadata = {
  title: {
    default: siteConfig.title,
    template: `%s | ${siteConfig.title}`,
  },
  description: siteConfig.description,
  keywords: [...siteConfig.keywords],
  icons: {
    icon: siteAssets.logo,
    apple: siteAssets.logo,
  },
  metadataBase: new URL(siteConfig.url),
  alternates: {
    canonical: routes.home,
  },
  openGraph: {
    type: "website",
    locale: "en_US",
    url: siteConfig.url,
    siteName: siteConfig.title,
    title: siteConfig.title,
    description: siteConfig.description,
    images: [
      {
        url: siteAssets.portraitSocial,
        width: 320,
        height: 320,
        alt: siteConfig.owner.name,
      },
    ],
  },
  twitter: {
    card: "summary",
    creator: `@${siteConfig.social.twitter}`,
    title: siteConfig.title,
    description: siteConfig.description,
    images: [siteAssets.portraitSocial],
  },
};

interface RootLayoutProps {
  readonly children: React.ReactNode;
}

export default function RootLayout({ children }: RootLayoutProps) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body
        className={`${inter.variable} ${robotoMono.variable} font-sans antialiased`}
      >
        <SiteRuntime />

        <div className="flex min-h-screen flex-col md:flex-row">
          <MobileHeader />
          <MobileSubtitle />
          <div className="hidden md:block shrink-0 border-r border-black/10 bg-surface dark:border-white/10 md:fixed md:inset-y-0 md:left-0 md:w-64 md:overflow-y-auto">
            <Sidebar />
          </div>

          <div className="flex min-h-screen min-w-0 flex-1 flex-col md:ml-64">
            <main className="flex-1 px-6 py-8 md:px-12 md:py-12">
              <PageTransition>{children}</PageTransition>
            </main>
            <Footer />
          </div>
        </div>

        <ScrollToTop />

      </body>
    </html>
  );
}
