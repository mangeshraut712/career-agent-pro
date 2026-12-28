import { secureGet } from "./secureStorage";
import { STORAGE_KEYS } from "./storageKeys";

export const JOB_STATUSES = [
  "analyzing",
  "resume_updated",
  "applied",
  "interviewing",
  "offer",
  "rejected",
] as const;

export type JobStatus = (typeof JOB_STATUSES)[number];

export interface StoredAnalyzedJob {
  id?: string;
  title?: string;
  company?: string;
  url?: string;
  status?: string;
  analyzedAt?: string;
  createdAt?: string;
  description?: string;
  skills?: string[];
  [key: string]: unknown;
}

export interface TrackedJobView {
  id: string;
  title: string;
  company: string;
  url: string;
  status: JobStatus;
  createdAt: string;
}

export function withStableIds<T extends object>(
  jobs: (T & { id?: string })[],
) {
  // Reserve all saved IDs before assigning any missing or duplicate ones.
  const reserved = new Set(jobs.flatMap((job) => (job.id ? [job.id] : [])));
  const seen = new Set<string>();
  let nextFallback = 0;
  return jobs.map((job, index) => {
    if (job.id && !seen.has(job.id)) {
      seen.add(job.id);
      return job;
    }
    nextFallback = Math.max(nextFallback, index);
    while (reserved.has(`job-${nextFallback}`)) nextFallback++;
    const id = `job-${nextFallback++}`;
    reserved.add(id);
    return { ...job, id };
  });
}

/** A different tab may have changed the tracker since this page loaded. */
export function trackerIsCurrent(displayed: readonly object[]): boolean {
  const saved = secureGet<StoredAnalyzedJob[]>(STORAGE_KEYS.ANALYZED_JOBS, []);
  if (!Array.isArray(saved) || saved.some((job) => !job || typeof job !== "object")) {
    return false;
  }
  return JSON.stringify(withStableIds(saved)) === JSON.stringify(displayed);
}

export function isJobStatus(value: unknown): value is JobStatus {
  return (
    typeof value === "string" &&
    (JOB_STATUSES as readonly string[]).includes(value)
  );
}

/**
 * Display shape for the dashboard. Unknown statuses fall back to analyzing.
 * Ids stay stable so a later status update can find the same record.
 */
export function toTrackedJob(
  job: StoredAnalyzedJob,
  index: number,
): TrackedJobView {
  return {
    id: job.id || `job-${index}`,
    title: job.title || "Unknown Job",
    company: job.company || "Unknown Company",
    url: job.url || "",
    status: isJobStatus(job.status) ? job.status : "analyzing",
    createdAt: job.createdAt || job.analyzedAt || new Date(0).toISOString(),
  };
}

export function updateStoredJobStatus<T extends StoredAnalyzedJob>(
  jobs: T[],
  jobId: string,
  status: JobStatus,
): T[] {
  return jobs.map((job) => (job.id === jobId ? { ...job, status } : job));
}

/**
 * Put a freshly analyzed job at the top of the saved list, replacing any
 * earlier record for the same URL. The tracker status (applied,
 * interviewing, ...) belongs to the user, so a re-analysis keeps it.
 */
export function upsertAnalyzedJob<T extends { url?: string }>(
  jobs: T[],
  job: T,
): T[] {
  const previous = jobs.find((saved) => saved.url === job.url) as
    (T & { status?: unknown }) | undefined;
  const merged =
    previous && isJobStatus(previous.status)
      ? { ...job, status: previous.status }
      : job;
  return [merged, ...jobs.filter((saved) => saved.url !== job.url)];
}

export function removeStoredJob<T extends { id?: string }>(
  jobs: T[],
  jobId: string,
): T[] {
  return jobs.filter((job) => job.id !== jobId);
}
