import { Children, isValidElement, type ReactNode } from "react";
import RevealOnScroll from "./RevealOnScroll";

interface RevealListProps {
  children: ReactNode;
}

export default function RevealList({ children }: RevealListProps) {
  return Children.toArray(children).map((child, index) => (
    <RevealOnScroll
      key={isValidElement(child) && child.key ? child.key : index}
      index={index}
    >
      {child}
    </RevealOnScroll>
  ));
}
