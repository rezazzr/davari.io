export const routes = {
  home: "/",
  blog: "/blog",
  post: (slug: string) => `/blog/${slug}`,
  publication: "/publication",
  projects: "/projects",
  project: (slug: string) => `/projects/${slug}`,
  teaching: "/teaching",
  course: (slug: string) => `/teaching/${slug}`,
  lecture: (course: string, lecture: string) => `/teaching/${course}/${lecture}`,
  faq: "/faq",
  year: (year: number) => `year-${year}`,
} as const;

export const siteAssets = {
  avatar: "/assets/img/reza_avatar.webp",
  logo: "/assets/img/monkey_logo.png",
  portrait: "/assets/img/reza_profile.webp",
  portraitSocial: "/assets/img/reza_profile.png",
  resume: "/assets/Reza_Davari_CV.pdf",
  image: (name: string) => `/assets/img/${name}`,
  teaching: (course: string, file: string) =>
    `/assets/teaching/${course}/${file}`,
} as const;
