import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { secureGet, secureSet } from "@/lib/secureStorage";
import { STORAGE_KEYS } from "@/lib/storageKeys";
import Dashboard from "../dashboard/page";
import Jobs from "./page";

const toast = vi.fn();
vi.mock("@/components/ui/Toast", () => ({ useToast: () => ({ toast }) }));

const job = {
  id: "one",
  title: "Reporter",
  company: "Example",
  url: "https://example.com/role",
  skills: [],
  requirements: [],
  status: "applied",
};

beforeEach(() => {
  toast.mockClear();
  secureSet(STORAGE_KEYS.ANALYZED_JOBS, [job]);
  secureSet(STORAGE_KEYS.CURRENT_JOB_FOR_RESUME, { title: "Previous" });
});

afterEach(() => {
  vi.restoreAllMocks();
});

function blockWrite(number = 1) {
  const write = Storage.prototype.setItem;
  let count = 0;
  vi.spyOn(Storage.prototype, "setItem").mockImplementation(function (
    this: Storage,
    key,
    value,
  ) {
    if (++count === number) throw new Error("QuotaExceededError");
    write.call(this, key, value);
  });
}

it.each([1, 2])(
  "stays on the analysis when write %i fails",
  async (failure) => {
    render(<Jobs />);
    fireEvent.click(await screen.findByText("Reporter"));
    const link = await screen.findByRole("link", { name: /Optimize Resume/ });
    blockWrite(failure);
    const click = new MouseEvent("click", { bubbles: true, cancelable: true });
    // Observe the click after React handles it without leaving this test page.
    let blocked = false;
    document.addEventListener(
      "click",
      (event) => {
        blocked = event.defaultPrevented;
        event.preventDefault();
      },
      { once: true },
    );
    fireEvent(link, click);
    expect(blocked).toBe(true);
    expect(toast).toHaveBeenLastCalledWith(expect.any(String), "error");
    expect(secureGet(STORAGE_KEYS.CURRENT_JOB_FOR_RESUME)).toEqual({
      title: "Previous",
    });
    fireEvent.click(screen.getByRole("button", { name: "Save job" }));
    expect(secureGet(STORAGE_KEYS.CURRENT_JOB_FOR_RESUME)).toEqual(job);
    expect(toast).toHaveBeenLastCalledWith(expect.any(String), "success");
  },
);

it.each(["jobs", "dashboard"])(
  "retains the job after a refused removal on %s",
  async (view) => {
    render(view === "jobs" ? <Jobs /> : <Dashboard />);
    const remove = await screen.findByRole("button", {
      name: /Remove Reporter/,
    });
    blockWrite();
    fireEvent.click(remove);
    expect(toast).toHaveBeenLastCalledWith(
      "Could not remove this job. Try again.",
      "error",
    );
    expect(remove).toBeInTheDocument();
    fireEvent.click(remove);
    expect(secureGet(STORAGE_KEYS.ANALYZED_JOBS)).toEqual([]);
  },
);

it("keeps the saved application status when the dashboard write fails", async () => {
  render(<Dashboard />);
  const status = await screen.findByLabelText(
    "Application status for Reporter",
  );
  blockWrite();
  fireEvent.change(status, { target: { value: "offer" } });
  expect(status).toHaveValue("applied");
  expect(toast).toHaveBeenLastCalledWith(expect.any(String), "error");
});

it.each([undefined, "duplicate"])(
  "removes just one listing with legacy id %s",
  async (id) => {
    const next = {
      ...job,
      id,
      title: "Analyst",
      url: "https://example.com/second",
    };
    const reserved = {
      ...job,
      id: "job-1",
      title: "Editor",
      url: "https://example.com/third",
    };
    secureSet(STORAGE_KEYS.ANALYZED_JOBS, [{ ...job, id }, next, reserved]);
    render(<Jobs />);
    fireEvent.click(
      await screen.findByRole("button", { name: "Remove Reporter" }),
    );
    expect(secureGet(STORAGE_KEYS.ANALYZED_JOBS)).toEqual([
      { ...next, id: expect.any(String) },
      reserved,
    ]);
    expect(
      screen.getByRole("button", { name: "Remove Analyst" }),
    ).toBeInTheDocument();
  },
);
