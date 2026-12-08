import { siteConfig, socialUrls } from "@/data/site-config";
import ExternalLink from "./ExternalLink";

export default function Footer() {
  return (
    <footer className="border-t border-black/10 dark:border-white/10 px-6 py-4 text-center text-sm text-text-muted">
      &copy; {new Date().getFullYear()} {siteConfig.owner.name} &middot;{" "}
      <ExternalLink
        href={socialUrls.github}
        className="hover:text-primary"
      >
        GitHub
      </ExternalLink>
    </footer>
  );
}
