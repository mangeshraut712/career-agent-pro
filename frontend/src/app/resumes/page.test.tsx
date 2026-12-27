import type { AnchorHTMLAttributes, ReactNode } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import ResumesPage from "./page";

const mocks = vi.hoisted(() => ({
  exportResumeDocx: vi.fn(),
  exportResumePdf: vi.fn(),
  toast: vi.fn(),
  post: vi.fn(),
  updateProfile: vi.fn(),
  currentJob: null as null | {
    title: string;
    company: string;
    description: string;
    requirements: string[];
    skills: string[];
  },
}));

const profile = {
  name: "Ada Lovelace",
  email: "ada@example.com",
  phone: "555-0100",
  summary: "Built analytical engines.",
  skills: ["Python"],
  experience: [],
  education: [],
};

vi.mock("@/lib/resumeExport", () => ({
  exportResumeDocx: mocks.exportResumeDocx,
  exportResumePdf: mocks.exportResumePdf,
}));

vi.mock("@/hooks/useAppData", () => ({
  useAppData: () => ({
    currentJob: mocks.currentJob,
    profile,
    updateProfile: mocks.updateProfile,
  }),
}));

vi.mock("axios", () => ({
  default: {
    post: (...args: unknown[]) => mocks.post(...args),
  },
}));

vi.mock("@/components/ui/Toast", () => ({
  useToast: () => ({ toast: mocks.toast }),
}));

vi.mock("next/link", () => ({
  default: ({
    children,
    href,
    ...props
  }: {
    children: ReactNode;
    href: string;
  } & AnchorHTMLAttributes<HTMLAnchorElement>) => (
    <a href={href} {...props}>
      {children}
    </a>
  ),
}));

describe("ResumesPage exports", () => {
  beforeEach(() => {
    mocks.exportResumeDocx.mockReset().mockResolvedValue(undefined);
    mocks.exportResumePdf.mockReset().mockResolvedValue(undefined);
    mocks.toast.mockReset();
    mocks.post.mockReset();
    mocks.updateProfile.mockReset().mockReturnValue("saved");
    mocks.currentJob = null;
    profile.skills = ["Python"];
  });

  it("uses the PDF export client instead of only showing a success message", async () => {
    render(<ResumesPage />);

    fireEvent.click(screen.getByRole("button", { name: /export pdf/i }));

    await waitFor(() => {
      expect(mocks.exportResumePdf).toHaveBeenCalledWith(
        expect.any(String),
        profile,
      );
    });
    expect(mocks.toast).toHaveBeenCalledWith(
      expect.stringMatching(/downloaded/i),
      "success",
    );
  });

  it("wires the DOCX control to the export client", async () => {
    render(<ResumesPage />);

    fireEvent.click(screen.getByRole("button", { name: /export as docx/i }));

    await waitFor(() => {
      expect(mocks.exportResumeDocx).toHaveBeenCalledWith(
        expect.any(String),
        profile,
      );
    });
    expect(mocks.toast).toHaveBeenCalledWith(
      expect.stringMatching(/downloaded/i),
      "success",
    );
  });

  it("prevents a second export while the first is still running", async () => {
    let finishExport: (() => void) | undefined;
    mocks.exportResumePdf.mockImplementation(
      () =>
        new Promise<void>((resolve) => {
          finishExport = resolve;
        }),
    );
    render(<ResumesPage />);

    const button = screen.getByRole("button", { name: /export pdf/i });
    fireEvent.click(button);
    await waitFor(() => expect(mocks.exportResumePdf).toHaveBeenCalledOnce());

    expect(button).toBeDisabled();
    fireEvent.click(button);
    expect(mocks.exportResumePdf).toHaveBeenCalledOnce();

    finishExport?.();
    await waitFor(() =>
      expect(mocks.toast).toHaveBeenCalledWith(
        expect.stringMatching(/downloaded/i),
        "success",
      ),
    );
  });

  function draft(offline = false, retry = false) {
    mocks.currentJob = {
      title: "Engineer",
      company: "Example",
      description: "Build interfaces.",
      requirements: [],
      skills: ["Python", "JavaScript", "SQL"],
    };
    if (offline) mocks.post.mockRejectedValueOnce(new Error("offline"));
    else mocks.post.mockResolvedValueOnce({
      data: {
        tailored_summary: "Proposed summary",
        section_improvements: {
          skills: {
            matched: ["Python"],
            missing: ["JavaScript", "SQL", " sql ", " PYTHON "],
            suggested_additions: ["SQL", "JavaScript", "Unlisted"],
          },
        },
      },
    });
    if (!retry) render(<ResumesPage />);
    fireEvent.click(screen.getByRole("button", { name: /draft résumé/i }));
  }

  it.each([false, true])("applies only the reviewed summary (offline %s)", async (offline) => {
    draft(offline);
    fireEvent.click(await screen.findByRole("button", { name: /apply ai edit/i }));
    expect(mocks.updateProfile).toHaveBeenCalledWith({
      ...profile,
      summary: offline
        ? "Seeking to contribute as Engineer at Example. Built analytical engines."
        : "Proposed summary",
    });
  });

  it.each([false, true])("adds only selected skills and keeps the summary (offline %s)", async (offline) => {
    draft(offline);
    const save = await screen.findByRole("button", { name: /add selected skills/i });
    expect(save).toBeDisabled();
    expect(screen.getAllByRole("checkbox")).toHaveLength(2);
    fireEvent.click(screen.getByRole("checkbox", { name: "SQL" }));
    fireEvent.click(save);
    expect(mocks.updateProfile).toHaveBeenCalledWith({
      ...profile,
      skills: ["Python", "SQL"],
    });
    expect(save).toBeDisabled();
  });

  it("clears skill selections on a new analysis", async () => {
    draft();
    fireEvent.click(await screen.findByRole("checkbox", { name: "SQL" }));
    draft(true, true);
    await screen.findByText(/Seeking to contribute/);
    expect(screen.getByRole("checkbox", { name: "SQL" })).not.toBeChecked();
    expect(mocks.updateProfile).not.toHaveBeenCalled();
  });

  it.each(["stale", "failed"])("explains a %s summary save without losing the draft", async (status) => {
    mocks.updateProfile.mockReturnValueOnce(status);
    draft();
    const apply = await screen.findByRole("button", { name: /apply ai edit/i });
    fireEvent.click(apply);
    expect(mocks.toast).toHaveBeenLastCalledWith(
      expect.stringMatching(status === "stale" ? /copy.*before reloading/i : /try again without reloading/i),
      "error",
    );
    fireEvent.click(apply);
    expect(mocks.toast).toHaveBeenLastCalledWith("Summary saved.", "success");
  });

  it("keeps selected skills available for retry if storage refuses the update", async () => {
    mocks.updateProfile.mockReturnValueOnce("failed");
    draft();
    const sql = await screen.findByRole("checkbox", { name: "SQL" });
    fireEvent.click(sql);
    const save = screen.getByRole("button", { name: /add selected skills/i });
    fireEvent.click(save);
    expect(sql).toBeChecked();
    expect(mocks.toast).toHaveBeenLastCalledWith(expect.stringMatching(/try again without reloading/i), "error");
    fireEvent.click(save);
    expect(mocks.toast).toHaveBeenLastCalledWith(expect.any(String), "success");
    expect(sql).not.toBeChecked();
  });

  it("does not count Java as JavaScript when the API is unavailable", async () => {
    profile.skills = ["Java"];
    mocks.currentJob = {
      title: "Frontend Engineer",
      company: "Example",
      description: "Build interfaces.",
      requirements: [],
      skills: ["JavaScript", "Python"],
    };
    mocks.post.mockRejectedValue(new Error("offline"));

    render(<ResumesPage />);
    fireEvent.click(screen.getByRole("button", { name: /draft résumé/i }));

    expect(await screen.findByText(/Verified Skills \(0\)/)).toBeInTheDocument();
    expect(screen.getByText(/Optimization Req\. \(2\)/)).toBeInTheDocument();
    expect(screen.getByText("JavaScript")).toBeInTheDocument();
  });
});
