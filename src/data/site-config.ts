export const siteConfig = {
  title: "Reza Davari",
  email: "davari.mreza@gmail.com",
  description: "Reza's notes and projects.",
  url: "https://davari.io",
  keywords: [
    "Mohammad Reza Davari",
    "Reza Davari",
    "Machine Learning",
    "NLP",
    "AI",
    "Artificial Intelligence",
  ],

  owner: {
    name: "Reza Davari",
    role: "Senior Applied Scientist",
    shortRole: "Sr. Applied Scientist",
    employer: {
      name: "Microsoft",
      url: "https://www.microsoft.com/en-us",
    },
    bio: "AI enthusiast, currently focused on Agentic Systems, Multimodal Models, and Continual Learning. A watermelon connoisseur. Based in Redmond, WA.",
  },

  social: {
    twitter: "davari_reza",
    github: "rezazzr",
    linkedin: "rezadavari",
    googleScholar: "4AztFtEAAAAJ",
  },

  analytics: {
    gaId: "G-3ME7D3DYYZ",
  },
} as const;

export const socialUrls = {
  x: `https://x.com/${siteConfig.social.twitter}`,
  twitter: `https://twitter.com/${siteConfig.social.twitter}`,
  github: `https://github.com/${siteConfig.social.github}`,
  linkedin: `https://linkedin.com/in/${siteConfig.social.linkedin}`,
  googleScholar: `https://scholar.google.com/citations?user=${siteConfig.social.googleScholar}`,
} as const;
