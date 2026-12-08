import { routes } from "@/lib/routes";

export interface NavItem {
  label: string;
  path: string;
}

export const navItems: NavItem[] = [
  { label: "About", path: routes.home },
  { label: "Publication", path: routes.publication },
  { label: "Teaching", path: routes.teaching },
  { label: "FAQ", path: routes.faq },
  { label: "Blog", path: routes.blog },
  { label: "Projects", path: routes.projects },
  // { label: "Baby Fund", path: routes.baby },
];
