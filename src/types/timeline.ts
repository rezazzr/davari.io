export interface TimelineOrganization {
  name: string;
  href: string;
  logo: string;
}

export interface TimelineItem {
  organizations: readonly TimelineOrganization[];
  period: string;
  role?: string;
  description: string;
}
