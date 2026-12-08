import { FaGithub, FaLinkedinIn } from "react-icons/fa";
import { FaXTwitter } from "react-icons/fa6";
import { SiGooglescholar } from "react-icons/si";
import { socialUrls } from "@/data/site-config";
import ExternalLink from "./ExternalLink";

const socialLinks = [
  {
    href: socialUrls.x,
    icon: FaXTwitter,
    label: "X",
  },
  {
    href: socialUrls.github,
    icon: FaGithub,
    label: "GitHub",
  },
  {
    href: socialUrls.linkedin,
    icon: FaLinkedinIn,
    label: "LinkedIn",
  },
  {
    href: socialUrls.googleScholar,
    icon: SiGooglescholar,
    label: "Google Scholar",
  },
];

interface SocialLinksProps {
  size?: number;
}

export default function SocialLinks({ size = 20 }: SocialLinksProps = {}) {
  return (
    <div className="flex gap-4">
      {socialLinks.map((link) => (
        <ExternalLink
          key={link.label}
          href={link.href}
          aria-label={link.label}
          className="text-text-muted transition-all hover:text-primary hover:scale-110 active:scale-90"
        >
          <link.icon size={size} />
        </ExternalLink>
      ))}
    </div>
  );
}
