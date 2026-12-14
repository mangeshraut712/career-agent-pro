import type { AnchorHTMLAttributes, ReactNode } from "react";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import CommunicationPage from "./page";

const mocks = vi.hoisted(() => ({
  toast: vi.fn(),
  post: vi.fn(),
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
  education: [{ institution: "Example University", degree: "Mathematics" }] as { institution: string; degree: string }[] | undefined,
};

vi.mock("@/hooks/useAppData", () => ({
  useAppData: () => ({
    currentJob: mocks.currentJob,
    profile,
    updateProfile: vi.fn(),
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

describe("Communication request contracts", () => {
  beforeEach(() => {
    mocks.post.mockReset().mockResolvedValue({ data: { content: "BACKEND CONTENT" } });
    mocks.toast.mockReset();
    mocks.currentJob = {
      title: "Backend Engineer", company: "Example Company", description: "Python services",
      requirements: ["Python"], skills: ["Python"],
    };
    profile.education = [{ institution: "Example University", degree: "Mathematics" }];
  });

  it.each([
    [null, "/generate-cover-letter"],
    [/Direct Outreach/i, "/generate-communication"],
  ])("includes education for the %s protocol", async (selection, endpoint) => {
    render(<CommunicationPage />);
    if (selection) fireEvent.click(screen.getByRole("button", { name: selection }));
    fireEvent.click(screen.getByRole("button", { name: /initialize studio/i }));
    await waitFor(() => expect(mocks.post).toHaveBeenCalled());
    const [url, body] = mocks.post.mock.calls[0];
    expect(url).toContain(endpoint);
    expect(body.resume_data.education).toEqual(profile.education);
    expect(await screen.findByDisplayValue("BACKEND CONTENT")).toBeInTheDocument();
  });

  it.each([[], undefined])("sends an empty education array for %s", async (education) => {
    profile.education = education;
    render(<CommunicationPage />);
    fireEvent.click(screen.getByRole("button", { name: /initialize studio/i }));
    await waitFor(() => expect(mocks.post).toHaveBeenCalled());
    expect(mocks.post.mock.calls[0][1].resume_data.education).toEqual([]);
  });
});
