"use client";
import { useState } from "react";
import Link from "next/link";
import styles from "./desk.module.css";

const examples = [
  [
    "Data analyst",
    "Explain changes in customer retention.",
    "Worked on analytics dashboards.",
    "Built a SQL cohort report that traced churn to the first week of onboarding.",
    "Which onboarding decision did the team make with your report?",
  ],
  [
    "Frontend engineer",
    "Ship accessible interfaces across devices.",
    "Helped improve the checkout page.",
    "Reworked checkout errors so keyboard users could find and correct invalid fields.",
    "How did you test the new flow with a screen reader?",
  ],
  [
    "Product manager",
    "Turn customer research into priorities.",
    "Managed the product roadmap.",
    "Used support interviews to prioritize saved drafts ahead of a new export format.",
    "How did you check whether saved drafts solved the problem?",
  ],
];
const steps = [
  [
    "/jobs",
    "Read the role",
    "Save a job description and identify the skills the hiring team is asking for.",
  ],
  [
    "/bullet-library",
    "Collect evidence",
    "Keep a library of examples you can defend in an interview.",
  ],
  [
    "/resumes",
    "Draft a résumé",
    "Choose relevant examples and review the wording before you send it.",
  ],
  [
    "/interview",
    "Practice your answers",
    "Prepare for questions about the decisions behind your work.",
  ],
];

export default function Home() {
  const [index, setIndex] = useState(0);
  const [, requirement, before, after, question] = examples[index];
  return (
    <div className={styles.desk}>
      <section className={styles.intro}>
        <div>
          <small>Career Agent Pro &nbsp; / &nbsp; Application desk</small>
          <h1>
            Make your work <em>count.</em>
          </h1>
          <p>
            Start with a job description. Match each requirement to something
            you’ve done, then use those examples in your résumé and interview.
          </p>
          <div className={styles.links}>
            <Link href="/jobs">
              Analyze a job <span aria-hidden>↗</span>
            </Link>
            <Link href="/profile">Upload résumé</Link>
          </div>
        </div>
        <div className={styles.paper}>
          <div className={styles.line}>
            <small>Example edit</small>
            <select
              aria-label="Example role"
              value={index}
              onChange={(e) => setIndex(Number(e.target.value))}
            >
              {examples.map(([role], i) => (
                <option key={role} value={i}>
                  {role}
                </option>
              ))}
            </select>
          </div>
          <div aria-live="polite">
            <small>Job requirement</small>
            <h2>{requirement}</h2>
            <small>First draft</small>
            <p>
              <del>{before}</del>
            </p>
            <small>With evidence</small>
            <p>
              <mark>{after}</mark>
            </p>
            <aside>
              <b>Interview follow-up</b>
              <br />
              {question}
            </aside>
          </div>
        </div>
      </section>
      <section className={styles.steps}>
        <div className={styles.line}>
          <h2>Application tools</h2>
          <Link href="/dashboard">Open dashboard →</Link>
        </div>
        {steps.map(([href, title, detail], i) => (
          <Link key={href} href={href}>
            <small>0{i + 1}</small>
            <b>{title}</b>
            <span>{detail}</span>
            <span aria-hidden>↗</span>
          </Link>
        ))}
      </section>
    </div>
  );
}
