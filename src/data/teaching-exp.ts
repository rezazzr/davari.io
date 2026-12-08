import { organizations } from "./organizations";
import type { TimelineItem } from "@/types/timeline";

export const teachingExp: TimelineItem[] = [
  {
    organizations: [organizations.concordia],
    period: "May 2018 - Dec 2019",
    role: "Teaching Assistant",
    description: `<br><ul>
    <li>Comp-472: Artificial Intelligence</li>
    <li>Comp-339: Combinatorics</li>
    <li>Comp-5361: Discrete Structures and Formal Languages</li>
    <li>Comp-335: Introduction to Theoretical Computer Science</li>
    </ul>`,
  },
  {
    organizations: [organizations.mcgill],
    period: "September 2015 - May 2016",
    role: "Teaching Assistant",
    description: `<br><ul> <li>Math-242: Analysis 1</li> <li>Math-255: Honours Analysis 2</li> </ul>`,
  },
  {
    organizations: [organizations.dawson],
    period: "September 2011 - May 2016",
    role: "Teaching Assistant",
    description: `<br><ul> <li>Linear Algebra</li> <li> Probability and Statistics</li> <li> Calculus 1, 2, and 3</li> </ul>`,
  },
  {
    organizations: [organizations.libertyTutoring],
    period: "September 2013 - May 2016",
    role: "Private Tutor",
    description: `<br><ul> <li>Linear Algebra</li> <li> Probability and Statistics</li> <li> Calculus 1, 2, and 3</li> <li>Waves and Optics</li> <li>Mechanics</li> <li>Electricity and Magnetism</li> </ul>`,
  },
];
