import { organizations } from "./organizations";
import type { TimelineItem } from "@/types/timeline";

export const careers: TimelineItem[] = [
  {
    organizations: [organizations.microsoft],
    period: "Aug 2025 - Present",
    role: "Senior Applied Scientist",
    description: `<br>
    <ul>
    <li>Built agentic evaluation pipelines for end-task product assessment, combining synthetic data generation, deterministic metrics, and LLM-as-judge evaluation to identify product-improvement opportunities</li>
    <li>Developed long-context and multimodal judge systems that ground evaluations in relevant document evidence, including agentic selection of only the pages/images actually used by product agents</li>
    <li>Shipped reusable internal judge SDK and reporting modules that convert evaluation results, telemetry, and logs into hierarchical failure analyses, root-cause insights, and actionable recommendations</li>
    </ul>`,
  },
  {
    organizations: [organizations.microsoft],
    period: "Jun 2024 - Aug 2024",
    role: "Applied Scientist Intern",
    description: `<br>
    <ul>
    <li>Developed a novel method for LLM system prompt migration and optimization, achieving SOTA on multiple NLP benchmarks</li>
    <li>Implemented automatic LLM-based metric creation and metric evaluation given a target feature</li>
    <li>Observed product lift for prompt migration, reducing manual migration time</li>
    </ul>`,
  },
  {
    organizations: [organizations.concordiaAi],
    period: "Nov 2023 - May 2024",
    role: "Data Scientist",
    description: `<br>
    <ul>
    <li>Developed and helped deploy an NLP solution using BERT to automatically populate evaluation forms of long complex legal government contracts</li>
    <li>Implemented content highlighting to help users verify the context used by the model to reach a decision for each evaluation criterion</li>
    <li>Contributed to scoping new projects and writing NLP project proposals for new clients and feature requests</li>
    </ul>`,
  },
  {
    organizations: [organizations.eiffel],
    period: "Mar 2023 - Oct 2023",
    role: "Machine Learning Project Contractor",
    description: `<br>
    <ul>
    <li>Developed an EOS X-ray image processing pipeline for 3D lower limb point cloud reconstruction, including bone and prosthetic segmentation</li>
    <li>Implemented fine-tuned Segment Anything Model (SAM) with manually labelled data for precise segmentation</li>
    <li>Created a Transformer-based neural network for 3D bone reconstruction from DRR and CT scan pairs. Deployed the pipeline on local servers for practical use</li>
    </ul>`,
  },
  {
    organizations: [organizations.amazon],
    period: "Jun 2022 - Sep 2022",
    role: "Applied Research Scientist Intern",
    description: `<br><ul>
    <li>Developed a novel method based on contrastive learning and self-prediction to learn universal user embeddings</li>
    <li>Applied the proposed user embedding to in-production downstream tasks and observed boost in performance</li>
    <li>The results were published in AMLC (Amazon internal Machine Learning Conference)</li>
    </ul>`,
  },
  {
    organizations: [organizations.ericsson],
    period: "Sep 2021 - Feb 2022",
    role: "ML Technical Support Specialist",
    description: `<br><ul>
    <li>Led the ML technical support of three projects: customer service chatbot, Python code completion, and sensitive log detection</li>
    <li>Carried out a series of NLP tutorials on the industrial applications of large scale language models</li>
    <li>Conducted workshops on data ingestion, processing, and visualisation</li>
    </ul>`,
  },
  {
    organizations: [organizations.ubisoft],
    period: "Sep 2021 - Feb 2022",
    role: "Data Scientist Intern",
    description: `<br><ul>
    <li>Implemented hierarchical span-based toxicity detection model on in-game chat data</li>
    <li>Collaborated on implementing data annotation procedures</li>
    </ul>`,
  },
  {
    organizations: [organizations.coveo],
    period: "Sep 2020 - Jun 2021",
    role: "ML Team Lead",
    description: `<br><ul>
    <li>Led a group of 6 ML Scientist and Engineers on several NLP projects</li>
    <li>Collaborated with the product managers to plan road maps and communicate with customers/stakeholders</li>
    <li>Researched and implemented multi-task learning models to improve information flow between tasks and reduce resource consumption</li>
    <li>Researched and implemented an extractive Question Answering system for clients with minimally labeled data</li>
    <li>Adapted Continual Learning techniques to mitigate catastrophic forgetting and reduce training costs</li>
    </ul>`,
  },
  {
    organizations: [organizations.coveo],
    period: "Sep 2019 - Sep 2020",
    role: "ML Scientist",
    description: `<br><ul>
    <li>Served ML models using TorchServe on Docker images in EMR</li>
    <li>Quantized and pruned the ML models to minimize the resources used and maximize throughput</li>
    <li>Implemented parallel and distributed model training on GPU</li>
    <li>Implemented a dynamic taxonomy prediction for queries, and used attention mechanism to gray-box the model</li>
    <li>Researched and implemented Transformer-based query retrieval system for long queries</li>
    <li>Implemented product content embedding based on product description and visual representation</li>
    <li>Participate in ML recruitment events and conduct technical interviews</li>
    <li>Initiated and organized "paper club", a bi-weekly workshop on the recent developments in ML</li>
    <li>Represented Coveo at NLP events such as
        <a href="https://drive.google.com/file/d/1cqAUonunUDAymbSQlb72MVsjOl1Ykd2X/view" target="_blank">MILA</a>,
        <a href="http://rali.iro.umontreal.ca/rali/?q=en" target="_blank">RALI</a>,
        <a href="https://www.meetup.com/en-AU/MTL-NLP/events/268964000/" target="_blank">MTL-NLP</a>, etc.</li>
    </ul>`,
  },
  {
    organizations: [organizations.coveo],
    period: "May 2019 - Sep 2019",
    role: "ML Developer Intern",
    description: `<br><ul>
    <li>Implemented parallel model building on EMR clusters</li>
    <li>Implemented bigram and trigram model for product recommendation: frequently bought together recommender</li>
    </ul>`,
  },
];
