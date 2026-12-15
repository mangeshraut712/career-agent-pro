import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import BulletLibraryPage from "./page";

const { post, toast } = vi.hoisted(() => ({ post: vi.fn(), toast: vi.fn() }));
vi.mock("axios", () => ({ default: { post } }));
vi.mock("@/components/ui/Toast", () => ({ useToast: () => ({ toast }) }));

const text = "Improved a synthetic reporting workflow.";
const clipboard = vi.fn();
const originalClipboard = Object.getOwnPropertyDescriptor(
  navigator,
  "clipboard",
);

async function selectBullets() {
  render(<BulletLibraryPage />);
  fireEvent.change(screen.getByPlaceholderText(/led cross-functional/i), {
    target: { value: text },
  });
  fireEvent.click(screen.getByRole("button", { name: "Save Bullet" }));
  fireEvent.change(screen.getByPlaceholderText(/paste a job description/i), {
    target: { value: "Synthetic reporting role" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Select Best Bullets" }));
  return screen.findByRole("button", { name: "Copy" });
}

describe("Bullet Library clipboard", () => {
  beforeEach(() => {
    toast.mockReset();
    clipboard.mockReset().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: { writeText: clipboard },
    });
    post.mockReset().mockResolvedValue({
      data: {
        selected_bullets: [
          {
            id: "fixture",
            text,
            competency: "execution",
            score: 1,
            analysis_score: 1,
          },
        ],
      },
    });
  });

  afterEach(() => {
    if (originalClipboard) {
      Object.defineProperty(navigator, "clipboard", originalClipboard);
    } else {
      Reflect.deleteProperty(navigator, "clipboard");
    }
  });

  it.each(["denied", "unavailable"])(
    "reports a %s clipboard without losing the selection",
    async (state) => {
      if (state === "denied") {
        clipboard.mockRejectedValue(
          new DOMException("Clipboard blocked", "NotAllowedError"),
        );
      } else {
        Object.defineProperty(navigator, "clipboard", {
          configurable: true,
          value: undefined,
        });
      }
      fireEvent.click(await selectBullets());

      await waitFor(() => {
        expect(toast).toHaveBeenCalledWith(
          "Could not access the clipboard. Copy the selected bullets manually.",
          "error",
        );
      });
      expect(screen.getAllByText(text)).toHaveLength(2);
      expect(toast).not.toHaveBeenCalledWith(
        "Selected bullets copied",
        "success",
      );
    },
  );

  it("reports success only after copying the selected text", async () => {
    fireEvent.click(await selectBullets());

    await waitFor(() => {
      expect(clipboard).toHaveBeenCalledWith(`• ${text}`);
      expect(toast).toHaveBeenCalledWith("Selected bullets copied", "success");
    });
  });
});
