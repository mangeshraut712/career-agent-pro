import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { toResumeExportPayload } from "@/lib/resumeExport";
import { secureGet, secureSet } from "@/lib/secureStorage";
import { sanitizeProfile } from "./profileData";
import type { ProfileData } from "./profileTypes";
import ProfilePage from "./page";

const toast = vi.fn();
vi.mock("@/components/ui/Toast", () => ({
  useToast: () => ({ toast }),
}));

const uploadedLabel = "Upload resume as PDF, DOCX, or TXT";

function completedParseStream(data: Record<string, unknown>) {
  const payload = `data: ${JSON.stringify({ status: "completed", data })}\n\n`;
  const encoded = new TextEncoder().encode(payload);
  let sent = false;
  return {
    ok: true,
    body: {
      getReader: () => ({
        read: async () => {
          if (sent) {
            return { done: true, value: undefined };
          }
          sent = true;
          return { done: false, value: encoded };
        },
      }),
    },
  };
}

function stubParse(data: Record<string, unknown>) {
  vi.stubGlobal(
    "fetch",
    vi.fn().mockResolvedValue(completedParseStream(data)),
  );
}

async function uploadResume() {
  render(<ProfilePage />);
  const input = await screen.findByLabelText(uploadedLabel);
  fireEvent.change(input, {
    target: {
      files: [new File(["resume"], "resume.txt", { type: "text/plain" })],
    },
  });
}

function savedProfile(): ProfileData | null {
  return secureGet<ProfileData>("profile");
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

beforeEach(() => {
  toast.mockReset();
});

describe("sanitizeProfile", () => {
  it("drops scalar fields of the wrong type instead of passing them through", () => {
    const result = sanitizeProfile({ name: ["Ada", "Lovelace"], email: 42 });
    expect(result.name).toBe("");
    expect(result.email).toBe("");
  });

  it("keeps well-formed fields around malformed ones", () => {
    const result = sanitizeProfile({
      name: "Ada Lovelace",
      skills: ["Python", 7, null, "SQL"],
      certifications: ["AWS", { name: "not a string" }],
    });
    expect(result.name).toBe("Ada Lovelace");
    expect(result.skills).toEqual(["Python", "SQL"]);
    expect(result.certifications).toEqual(["AWS"]);
  });

  it("returns an empty profile for a non-object value", () => {
    expect(sanitizeProfile(null)).toMatchObject({ name: "", skills: [] });
    expect(sanitizeProfile("garbage")).toMatchObject({ name: "", skills: [] });
  });

  it("reads the title from either key models use", () => {
    expect(sanitizeProfile({ jobTitle: "Engineer" }).title).toBe("Engineer");
    expect(sanitizeProfile({ title: "Analyst" }).title).toBe("Analyst");
  });
});

describe("ProfilePage resume parse", () => {
  it.each(["closed", "interrupted", "invalid"])(
    "keeps the current contact details when the stream is %s",
    async (outcome) => {
      secureSet("profile", { email: "original@example.org", linkedin: "original" });
      const preview = { status: "heuristics", data: { email: "partial@example.org", linkedin: "partial" } };
      const read = vi.fn().mockResolvedValueOnce({
        done: false,
        value: new TextEncoder().encode(`data: ${JSON.stringify(preview)}\n\n`),
      });
      if (outcome === "interrupted") read.mockRejectedValueOnce(new Error("offline"));
      if (outcome === "invalid") {
        read.mockResolvedValueOnce({
          done: false,
          value: new TextEncoder().encode('data: {"status":"completed","data":null}\n\n'),
        });
      }
      read.mockResolvedValue({ done: true });
      vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
        ok: true, body: { getReader: () => ({ read }) },
      }));

      await uploadResume();
      await screen.findByText("Update from Resume");
      expect(screen.getByDisplayValue("original@example.org")).toBeInTheDocument();
      expect(screen.getByDisplayValue("original")).toBeInTheDocument();
      expect(toast).toHaveBeenCalledWith(expect.any(String), "error");
      fireEvent.click(screen.getByRole("button", { name: "Save Profile" }));
      expect(savedProfile()?.email).toBe("original@example.org");
    },
  );

  it("does not replace edits saved while a resume is still loading", async () => {
    secureSet("profile", { name: "Previous" });
    let finish!: (response: ReturnType<typeof completedParseStream>) => void;
    const pending = new Promise((resolve) => { finish = resolve; });
    vi.stubGlobal("fetch", vi.fn().mockReturnValue(pending));
    await uploadResume();
    const name = await screen.findByDisplayValue("Previous");
    fireEvent.change(name, { target: { value: "Edited" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Profile" }));
    expect(savedProfile()?.name).toBe("Edited");
    finish(completedParseStream({ name: "Imported" }));
    await screen.findByText("Update from Resume");
    expect(name).toHaveValue("Edited");
    expect(savedProfile()?.name).toBe("Edited");
    expect(toast).toHaveBeenLastCalledWith(expect.stringContaining("changed"), "error");
  });

  it("accepts a fresh retry after a truncated stream and saves only the final event", async () => {
    const data = new TextEncoder().encode(
      'data: {"status":"heuristics","data":{"email":"draft@example.org"}}\r\n\r\n' +
      'data: {"status":"completed","data":{"name":"Zoë","email":"final@example.org"}}\r\n\r\n',
    );
    const stream = (bytes: Uint8Array) => ({
      ok: true,
      body: new ReadableStream({
        start(controller) {
          for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
          controller.close();
        },
      }),
    });
    vi.stubGlobal("fetch", vi.fn()
      .mockResolvedValueOnce(stream(data.slice(0, -4)))
      .mockResolvedValueOnce(stream(data)));

    await uploadResume();
    await screen.findByText("Update from Resume");
    expect(savedProfile()).toBeNull();
    expect(toast).toHaveBeenCalledWith(expect.any(String), "error");
    fireEvent.change(screen.getByLabelText(uploadedLabel), {
      target: { files: [new File(["retry"], "resume.txt", { type: "text/plain" })] },
    });
    await waitFor(() => {
      expect(savedProfile()).toMatchObject({ name: "Zoë", email: "final@example.org" });
    });
    expect(toast).toHaveBeenLastCalledWith(expect.any(String), "success");
  });

  it("keeps both abbreviated month endpoints when the parser supplies only one", async () => {
    stubParse({
      name: "Alex Example",
      email: "alex@example.org",
      experience: [
        { start_date: "January 2021", duration: "Jan '21-Dec '22" },
        { end_date: "December 2022", duration: "Jan ’21-Dec ’22" },
        { duration: "Sept. ’23-Present" },
        { duration: "Jan '21" },
      ],
    });
    await uploadResume();
    await waitFor(() => expect(savedProfile()?.experience).toHaveLength(4));
    expect(toResumeExportPayload(savedProfile()!).experience.map(item => item.duration)).toEqual([
      "January 2021 - Dec '22", "Jan ’21 - December 2022", "Sept. ’23 - Present", "Jan '21",
    ]);
  });

  it("splits compact ISO and slash ranges without duplicating an explicit endpoint", async () => {
    stubParse({
      name: "Alex Example",
      email: "alex@example.org",
      experience: [
        { start_date: "2020-01", duration: "2020-01-2022-10" },
        { end_date: "2022-10-01", duration: "2020-01-29-2022-10-01" },
        { duration: "2020-01-29-Present" },
        { duration: "05/21-12/22", end_date: "12/22" },
        { duration: "05/21" },
      ],
    });
    await uploadResume();
    await waitFor(() => expect(savedProfile()?.experience).toHaveLength(5));
    const saved = savedProfile()!;
    expect(saved.experience[2].startDate).toBe("2020-01-29");
    expect(saved.experience[2].endDate).toBe("Present");
    expect(toResumeExportPayload(saved).experience.map(item => item.duration)).toEqual([
      "2020-01 - 2022-10", "2020-01-29 - 2022-10-01", "2020-01-29 - Present", "05/21 - 12/22", "05/21",
    ]);
  });

  it("preserves compact current and month ranges alongside explicit dates", async () => {
    stubParse({
      name: "Alex Example",
      email: "alex@example.org",
      experience: [
        { start_date: "Jan 2020", duration: "2020-Present" },
        { start_date: "Jan 2021", duration: "Jan 2021-Dec 2022" },
        { end_date: "July 2024", duration: "2023-2024" },
        { duration: "2023-11-24" },
        { duration: "2023-11" },
      ],
    });
    await uploadResume();
    await waitFor(() => expect(savedProfile()?.experience).toHaveLength(5));
    const saved = savedProfile()!;
    expect(toResumeExportPayload(saved).experience.map(item => item.duration)).toEqual([
      "Jan 2020 - Present", "Jan 2021 - Dec 2022", "2023 - July 2024", "2023-11-24", "2023-11",
    ]);
  });

  it("keeps compact ranges and abbreviated starts in the saved profile and export", async () => {
    stubParse({
      name: "Alex Example",
      email: "alex@example.org",
      experience: [
        { start_date: "Jan 2020", duration: "Jan 2020 to Present" },
        { start_date: "2020", duration: "2020-2022" },
        { start_date: "2021", duration: "Present" },
        { end_date: "2022", duration: "Jan '21" },
        { end_date: "2023", duration: "05/21" },
        { start_date: "March 2021", end_date: "April 2023", duration: "2021 - 2023" },
        { duration: "2021-05" },
      ],
    });
    await uploadResume();
    await waitFor(() => expect(savedProfile()?.experience).toHaveLength(7));
    const saved = savedProfile()!;
    expect(saved.experience[2].endDate).toBe("Present");
    expect(toResumeExportPayload(saved).experience.map(item => item.duration)).toEqual([
      "Jan 2020 - Present", "2020 - 2022", "2021 - Present", "Jan '21 - 2022",
      "05/21 - 2023", "March 2021 - April 2023", "2021-05",
    ]);
  });

  it("uses explicit dates when the duration is elapsed time", async () => {
    stubParse({
      name: "Alex Example",
      email: "alex@example.org",
      experience: [
        { duration: "2 years", start_date: "Jan 2021", end_date: "Dec 2022" },
        { duration: "6 months", start_date: "May 2024" },
        { duration: "2020-01-01", end_date: "2020-01-01" },
        { duration: "9 months" },
        { duration: "2020-02-10", end_date: "2022-02-10" },
        { duration: "2 years", end_date: "May 2023" },
        { duration: "2018 – 2020", start_date: "2018" },
      ],
    });
    await uploadResume();
    await waitFor(() => expect(savedProfile()?.experience).toHaveLength(7));
    const saved = savedProfile()!;
    expect(toResumeExportPayload(saved).experience.map((item) => item.duration)).toEqual([
      "Jan 2021 - Dec 2022", "May 2024", "2020-01-01", "9 months",
      "2020-02-10 - 2022-02-10", "May 2023", "2018 - 2020",
    ]);
  });

  it("exports only employment dates supplied by the resume", async () => {
    stubParse({
      name: "Alex Example",
      email: "alex@example.org",
      experience: [
        { company: "Example", start_date: "2023" },
        { role: "Designer" },
        { duration: "2019 – 2021" },
        { duration: "2020-02-10" },
        { start_date: "May 2017", end_date: "June 2018" },
        { duration: "Jan 2024 - Present" },
        { duration: "2017 - 2019" },
      ],
    });

    await uploadResume();
    await waitFor(() => expect(savedProfile()?.experience).toHaveLength(7));
    const saved = savedProfile()!;
    expect(saved.experience.map(({ startDate, endDate }) => [startDate, endDate])).toEqual([
      ["2023", ""],
      ["", ""],
      ["2019", "2021"],
      ["2020-02-10", ""],
      ["May 2017", "June 2018"],
      ["Jan 2024", "Present"],
      ["2017", "2019"],
    ]);
    expect(toResumeExportPayload(saved).experience.map((item) => item.duration)).toEqual([
      "2023", "", "2019 - 2021", "2020-02-10", "May 2017 - June 2018",
      "Jan 2024 - Present", "2017 - 2019",
    ]);
  });

  it("stores the parsed profile so a reload can read it", async () => {
    stubParse({
      name: "Ada Lovelace",
      email: "ada@example.com",
      skills: ["Python"],
      summary: "Analytical engines.",
    });

    await uploadResume();

    await waitFor(() => {
      const saved = savedProfile();
      expect(saved?.name).toBe("Ada Lovelace");
      expect(saved?.email).toBe("ada@example.com");
      expect(saved?.skills).toEqual(["Python"]);
    });
  });

  it("keeps saved projects and certifications when the resume lists none", async () => {
    secureSet("profile", {
      name: "",
      title: "",
      email: "",
      phone: "",
      location: "",
      linkedin: "",
      github: "",
      portfolio: "",
      jobSearchStatus: "actively_looking",
      experience: [],
      education: [],
      projects: [{ id: "p1", name: "Portfolio site", description: "" }],
      certifications: ["AWS Solutions Architect"],
      skills: [],
      preferredSkills: [],
      summary: "",
    });
    stubParse({ name: "Ada Lovelace", email: "ada@example.com" });

    await uploadResume();

    await waitFor(() => {
      const saved = savedProfile();
      expect(saved?.name).toBe("Ada Lovelace");
      // The hand-added entry survives the import.
      expect(saved?.projects).toEqual([
        expect.objectContaining({ id: "p1", name: "Portfolio site" }),
      ]);
      expect(saved?.certifications).toEqual(["AWS Solutions Architect"]);
    });
  });

  it("does not save a name of the wrong type, and the page still renders after reload", async () => {
    secureSet("profile", { ...sanitizeProfile({}), name: "Ada Lovelace" });
    stubParse({ name: ["Ada", "Lovelace"], email: "ada@example.com" });

    await uploadResume();

    await waitFor(() => {
      const saved = savedProfile();
      expect(saved?.name).toBe("Ada Lovelace");
      expect(saved?.email).toBe("ada@example.com");
    });
  });

  it("still opens when storage already holds a malformed record", async () => {
    secureSet("profile", { name: ["Ada", "Lovelace"], skills: "Python" });

    render(<ProfilePage />);

    expect(await screen.findByLabelText(uploadedLabel)).toBeInTheDocument();
  });

  it("tells the user when the browser refuses to save", async () => {
    // secureSet leaves an existing key untouched when it fails, so this test
    // only means something if storage is empty to begin with. setup.ts clears
    // it globally; assert that here so losing that clear fails loudly.
    expect(savedProfile()).toBeNull();

    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("QuotaExceededError");
    });
    stubParse({ name: "Ada Lovelace" });

    await uploadResume();

    await waitFor(() => {
      expect(toast).toHaveBeenCalledWith(
        expect.stringContaining("will not survive a reload"),
        "error",
      );
    });
    expect(toast).not.toHaveBeenCalledWith(
      "Profile Synchronization Complete!",
      "success",
    );
    expect(savedProfile()).toBeNull();
  });

  it("reports success only when the profile was actually saved", async () => {
    stubParse({ name: "Ada Lovelace" });

    await uploadResume();

    await waitFor(() => {
      expect(toast).toHaveBeenCalledWith(
        "Profile Synchronization Complete!",
        "success",
      );
    });
    expect(savedProfile()?.name).toBe("Ada Lovelace");
  });
});

describe("ProfilePage manual save", () => {
  it("keeps the draft and the previous record when storage refuses a save, then retries", async () => {
    secureSet("profile", { name: "Previous" });
    render(<ProfilePage />);
    const input = await screen.findByDisplayValue("Previous");
    const save = screen.getByRole("button", { name: "Save Profile" });
    fireEvent.change(input, { target: { value: "Draft" } });
    vi.spyOn(Storage.prototype, "setItem").mockImplementationOnce(() => {
      throw new Error("QuotaExceededError");
    });

    fireEvent.click(save);
    expect(toast).toHaveBeenCalledWith(expect.any(String), "error");
    expect(toast).not.toHaveBeenCalledWith(expect.any(String), "success");
    expect(save).toHaveTextContent("Save Profile");
    expect(input).toHaveValue("Draft");
    expect(savedProfile()?.name).toBe("Previous");

    fireEvent.click(save);
    expect(savedProfile()?.name).toBe("Draft");
    expect(toast).toHaveBeenLastCalledWith(expect.any(String), "success");
    expect(save).toHaveTextContent("Saved");
    fireEvent.change(input, { target: { value: "New edit" } });
    expect(save).toHaveTextContent("Save Profile");
  });
});
