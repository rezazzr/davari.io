import type { TimelineOrganization } from "@/types/timeline";

export const organizations = {
  amazon: {
    name: "Amazon (Science)",
    href: "https://www.amazon.science/",
    logo: "amazon_science.webp",
  },
  concordia: {
    name: "Concordia University",
    href: "https://www.concordia.ca/",
    logo: "concordia.webp",
  },
  concordiaAi: {
    name: "Concordia Applied AI Institute",
    href: "https://www.concordia.ca/research/applied-ai-institute.html",
    logo: "concordia.webp",
  },
  coveo: {
    name: "Coveo Solutions Inc.",
    href: "https://www.coveo.com/en",
    logo: "coveo.webp",
  },
  dawson: {
    name: "Dawson College",
    href: "https://www.dawsoncollege.qc.ca/",
    logo: "dawson.webp",
  },
  eiffel: {
    name: "Eiffel MedTech",
    href: "https://www.eiffelmedtech.com/?lang=en",
    logo: "EiffelMedTech.webp",
  },
  ericsson: {
    name: "Ericsson",
    href: "https://www.ericsson.com/en",
    logo: "ericsson.webp",
  },
  libertyTutoring: {
    name: "Liberty Tutoring",
    href: "https://www.libertytutoring.ca/",
    logo: "liberty.webp",
  },
  mcgill: {
    name: "McGill University",
    href: "https://www.mcgill.ca/",
    logo: "mcgill.webp",
  },
  microsoft: {
    name: "Microsoft",
    href: "https://www.microsoft.com/en-us",
    logo: "msft_logo.webp",
  },
  mila: {
    name: "Mila",
    href: "https://mila.quebec/en/",
    logo: "mila.webp",
  },
  ubisoft: {
    name: "Ubisoft Divertissements Inc.",
    href: "https://montreal.ubisoft.com/en/",
    logo: "ubisoft.webp",
  },
} as const satisfies Record<string, TimelineOrganization>;
