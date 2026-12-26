import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import Communication from "./communication/page";
import Outreach from "./outreach/page";

const { toast, post } = vi.hoisted(() => ({ toast: vi.fn(), post: vi.fn() }));
vi.mock("@/components/ui/Toast", () => ({ useToast: () => ({ toast }) }));
vi.mock("axios", () => ({ default: { post } }));
vi.mock("@/hooks/useAppData", () => ({
  useAppData: () => ({
    currentJob: {
      title: "Engineer",
      company: "Example",
      description: "Example",
    },
    profile: null,
  }),
}));

const writeText = vi.fn();
const button = (name: RegExp) => screen.getByRole("button", { name });
const copy = () => fireEvent.click(button(/copy source/i));
const denial = new DOMException("Blocked", "NotAllowedError");
const original = Object.getOwnPropertyDescriptor(navigator, "clipboard");

afterEach(() => {
  if (original) Object.defineProperty(navigator, "clipboard", original);
  else Reflect.deleteProperty(navigator, "clipboard");
  vi.resetAllMocks();
});

async function openDraft(page: string) {
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: { writeText },
  });
  if (page === "communication") {
    post.mockResolvedValue({ data: { content: "Draft" } });
    render(<Communication />);
    fireEvent.click(button(/initialize studio/i));
  } else {
    const message = {
      track: "direct",
      tier: "tier_1",
      channel: "email",
      tips: [],
    };
    post.mockResolvedValue({
      data: {
        preparation_checklist: [],
        messages: [
          { ...message, subject: "Example", message: "Draft" },
          { ...message, subject: "Another", message: "Second" },
        ],
      },
    });
    render(<Outreach />);
    fireEvent.click(button(/initiate engagement matrix/i));
    fireEvent.click(await screen.findByRole("button", { name: /Example/i }));
  }
  await screen.findByRole("button", { name: /copy source/i });
  toast.mockClear();
}

it.each(["communication", "outreach"])(
  "allows retry after a denied %s copy",
  async (page) => {
    await openDraft(page);
    writeText.mockRejectedValueOnce(denial).mockResolvedValueOnce(undefined);
    copy();
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(
        expect.stringMatching(/manually/i),
        "error",
      ),
    );
    copy();
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(expect.any(String), "success"),
    );
    expect(writeText).toHaveBeenLastCalledWith(
      page === "communication" ? "Draft" : "Subject: Example\n\nDraft",
    );
  },
);

it.each(["communication", "outreach"])(
  "ignores a late %s copy after the draft changes",
  async (page) => {
    await openDraft(page);
    let finish!: () => void;
    writeText.mockReturnValueOnce(
      new Promise<void>((resolve) => {
        finish = resolve;
      }),
    );
    copy();
    if (page === "communication") {
      fireEvent.change(await screen.findByDisplayValue("Draft"), {
        target: { value: "Edited" },
      });
    } else {
      fireEvent.click(button(/Another/i));
    }
    await act(async () => finish());
    expect(toast).not.toHaveBeenCalled();
    expect(button(/copy source/i)).toBeEnabled();
  },
);

it("offers manual copying if the Clipboard API is missing", async () => {
  await openDraft("communication");
  Object.defineProperty(navigator, "clipboard", {
    configurable: true,
    value: undefined,
  });
  copy();
  expect(toast).toHaveBeenCalledWith(
    expect.stringMatching(/manually/i),
    "error",
  );
  expect(await screen.findByDisplayValue("Draft")).toBeInTheDocument();
});

it("ignores an earlier failure after a new copy succeeds", async () => {
  await openDraft("outreach");
  let reject!: (error: Error) => void;
  writeText.mockReturnValueOnce(
    new Promise<void>((_, fail) => {
      reject = fail;
    }),
  );
  copy();
  copy();
  await screen.findByRole("button", { name: "Copied" });
  await act(async () => reject(denial));
  expect(toast).toHaveBeenCalledTimes(1);
  expect(toast).toHaveBeenCalledWith(expect.any(String), "success");
});

it("shows the editable fallback as soon as Copy Source is offered", async () => {
  const log = vi.spyOn(console, "error").mockImplementation(() => {});
  try {
    post.mockRejectedValueOnce(new Error("Offline"));
    render(<Communication />);
    fireEvent.click(button(/initialize studio/i));
    await screen.findByRole("button", { name: /copy source/i });
    expect(screen.getByRole<HTMLTextAreaElement>("textbox").value).toContain(
      "Engineer position at Example",
    );
  } finally {
    log.mockRestore();
  }
});

it.each(["success", "failure"])(
  "retires a pending copy %s when regeneration starts",
  async (outcome) => {
    await openDraft("communication");
    let settle!: () => void;
    writeText.mockReturnValueOnce(
      new Promise<void>((resolve, reject) => {
        settle = outcome === "success" ? resolve : () => reject(denial);
      }),
    );
    copy();
    let replace!: () => void;
    post.mockReturnValueOnce(
      new Promise((resolve) => {
        replace = () => resolve({ data: { content: "Replacement" } });
      }),
    );
    fireEvent.click(button(/re-synthesize/i));
    await act(async () => settle());
    expect(toast).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: /copy source/i })).toBeNull();
    await act(async () => replace());
    await screen.findByDisplayValue("Replacement");
    await act(async () => copy());
    expect(writeText).toHaveBeenLastCalledWith("Replacement");
  },
);

it.each(["success", "failure"])(
  "does not offer the previous template for copying after a late %s",
  async (outcome) => {
    await openDraft("communication");
    let finish!: () => void;
    post.mockReturnValueOnce(
      new Promise((resolve, reject) => {
        finish = () =>
          outcome === "success"
            ? resolve({ data: { content: "Old letter" } })
            : reject(new Error("Offline"));
      }),
    );
    fireEvent.click(button(/re-synthesize/i));
    fireEvent.click(button(/direct outreach/i));
    await act(async () => finish());
    expect(screen.queryByRole("button", { name: /copy source/i })).toBeNull();
    expect(toast).not.toHaveBeenCalled();
    post.mockResolvedValueOnce({ data: { content: "New email" } });
    fireEvent.click(
      await screen.findByRole("button", { name: /initialize studio/i }),
    );
    await screen.findByDisplayValue("New email");
    await act(async () => copy());
    expect(writeText).toHaveBeenCalledWith("New email");
  },
);
