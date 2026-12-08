import Script from "next/script";
import { siteConfig, socialUrls } from "@/data/site-config";
import { siteAssets } from "@/lib/routes";

const themeBootstrap = `(function(){try{var t=localStorage.getItem("theme");if(t==="dark"||(!t&&matchMedia("(prefers-color-scheme:dark)").matches)){document.documentElement.classList.add("dark")}}catch(e){}})()`;

const personSchema = {
  "@context": "https://schema.org",
  "@type": "Person",
  name: siteConfig.owner.name,
  url: siteConfig.url,
  image: `${siteConfig.url}${siteAssets.portraitSocial}`,
  jobTitle: siteConfig.owner.role,
  worksFor: {
    "@type": "Organization",
    name: siteConfig.owner.employer.name,
    url: siteConfig.owner.employer.url,
  },
  alumniOf: [
    { "@type": "CollegeOrUniversity", name: "Concordia University" },
    { "@type": "ResearchOrganization", name: "Mila - Quebec AI Institute" },
  ],
  sameAs: [
    socialUrls.twitter,
    socialUrls.github,
    socialUrls.linkedin,
    socialUrls.googleScholar,
  ],
  knowsAbout: [
    "Machine Learning",
    "NLP",
    "Artificial Intelligence",
    "Continual Learning",
    "Agentic Systems",
  ],
};

export default function SiteRuntime() {
  return (
    <>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(personSchema) }}
      />
      <script dangerouslySetInnerHTML={{ __html: themeBootstrap }} />
      <Script
        src={`https://www.googletagmanager.com/gtag/js?id=${siteConfig.analytics.gaId}`}
        strategy="lazyOnload"
      />
      <Script id="gtag-init" strategy="lazyOnload">
        {`window.dataLayer=window.dataLayer||[];function gtag(){dataLayer.push(arguments);}gtag('js',new Date());gtag('config','${siteConfig.analytics.gaId}');`}
      </Script>
    </>
  );
}
