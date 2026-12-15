import { describe, expect, it } from "vitest";
import {
  removeStoredJob,
  toTrackedJob,
  updateStoredJobStatus,
  upsertAnalyzedJob,
  withStableIds,
} from "@/lib/trackedJobs";

const saved = {
  id: "job-1",
  url: "https://www.linkedin.com/jobs/view/1",
  title: "Platform Engineer",
  company: "Acme",
  description: "Build APIs",
  skills: ["Python", "Go"],
  matchScore: 80,
  analyzedAt: "2026-01-01T00:00:00.000Z",
  status: "applied",
};

describe("tracked job storage", () => {
  it("keeps a saved status instead of resetting every job to analyzing", () => {
    const view = toTrackedJob(saved, 0);
    expect(view.status).toBe("applied");
    expect(view.createdAt).toBe("2026-01-01T00:00:00.000Z");
  });

  it("preserves the full analysis when status changes or a job is removed", () => {
    const updated = updateStoredJobStatus([saved], "job-1", "interviewing");
    expect(updated[0].status).toBe("interviewing");
    expect(updated[0].description).toBe("Build APIs");
    expect(updated[0].skills).toEqual(["Python", "Go"]);
    expect(updated[0].matchScore).toBe(80);

    const removed = removeStoredJob(
      [saved, { ...saved, id: "job-2", title: "Other" }],
      "job-1",
    );
    expect(removed).toEqual([{ ...saved, id: "job-2", title: "Other" }]);
  });

  it("assigns unique ids without taking an existing job's id", () => {
    const first = { id: "job-1", title: "First" };
    const legacy = { title: "Legacy", description: "Keep me" };
    const reserved = { id: "job-2", title: "Reserved" };
    const jobs = withStableIds([first, legacy, reserved]);
    expect(jobs.map((job) => job.id)).toEqual(["job-1", "job-3", "job-2"]);
    expect(jobs[0]).toBe(first);
    expect(updateStoredJobStatus(jobs, "job-3", "offer")).toEqual([
      first, { ...legacy, id: "job-3", status: "offer" }, reserved,
    ]);
    expect(removeStoredJob(jobs, "job-3")).toEqual([first, reserved]);
    expect(withStableIds(jobs)[1]).toBe(jobs[1]);
  });

  it("repairs saved duplicate ids without changing the first record", () => {
    const first = { id: "job-0", title: "First" };
    const second = { id: "job-0", title: "Another" };
    const jobs = withStableIds([first, second]);
    expect(jobs[0]).toBe(first);
    expect(jobs[1]).toEqual({ id: "job-1", title: "Another" });
    expect(removeStoredJob(jobs, "job-1")).toEqual([first]);
  });

  it("ignores an unknown status and keeps a stable id that can be updated", () => {
    const stored = withStableIds([
      { title: "Role", status: "ghost", description: "Keep me" },
    ]);
    expect(stored[0].id).toBe("job-0");
    expect(stored[0].description).toBe("Keep me");
    const view = toTrackedJob(stored[0], 0);
    expect(view.status).toBe("analyzing");
    const updated = updateStoredJobStatus(stored, view.id, "offer");
    expect(updated[0].status).toBe("offer");
    expect(updated[0].description).toBe("Keep me");
  });
});

describe("upsertAnalyzedJob", () => {
  it("keeps the tracker status when the same URL is analyzed again", () => {
    const jobs = [
      {
        id: "job-1",
        url: "https://example.com/a",
        title: "Old",
        status: "applied",
      },
      { id: "job-2", url: "https://example.com/b", title: "Other" },
    ];
    const result = upsertAnalyzedJob(jobs, {
      id: "job-3",
      url: "https://example.com/a",
      title: "Re-analyzed",
    });
    expect(result).toHaveLength(2);
    expect(result[0]).toMatchObject({
      id: "job-3",
      title: "Re-analyzed",
      status: "applied",
    });
    expect(result[1].id).toBe("job-2");
  });

  it("adds a new job without inventing a status", () => {
    const result = upsertAnalyzedJob([], {
      id: "job-1",
      url: "https://example.com/a",
    });
    expect(result).toEqual([{ id: "job-1", url: "https://example.com/a" }]);
  });
});
