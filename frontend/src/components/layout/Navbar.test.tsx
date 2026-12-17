import type { AnchorHTMLAttributes, ReactNode } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Navbar } from "@/components/layout/Navbar";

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

vi.mock("next/navigation", () => ({
  usePathname: () => "/",
}));

function mockSystemTheme() {
  const media = Object.assign(new EventTarget(), {
    matches: false,
    media: "(prefers-color-scheme: dark)",
  });
  vi.stubGlobal("matchMedia", () => media);

  return (prefersDark: boolean) => {
    act(() => {
      media.matches = prefersDark;
      media.dispatchEvent(
        Object.assign(new Event("change"), { matches: prefersDark }),
      );
    });
  };
}

afterEach(() => {
  vi.unstubAllGlobals();
  document.documentElement.classList.remove("dark");
});

describe("Navbar", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("names the profile link and listens for scroll passively", () => {
    const addEventListener = vi.spyOn(window, "addEventListener");
    render(<Navbar />);

    expect(screen.getByRole("link", { name: "Profile" })).toHaveAttribute(
      "href",
      "/profile",
    );
    expect(
      screen.getByRole("navigation", { name: "Primary" }),
    ).toBeInTheDocument();

    const scrollListener = addEventListener.mock.calls.find(
      (call) => call[0] === "scroll",
    );
    expect(scrollListener?.[2]).toMatchObject({ passive: true });
  });

  it("exposes the mobile menu state", () => {
    render(<Navbar />);
    const menu = screen.getByRole("button", { name: "Open menu" });
    expect(menu).toHaveAttribute("aria-expanded", "false");
    expect(menu).toHaveAttribute("aria-controls", "mobile-nav");
  });

  it("closes the mobile menu when Escape is pressed", () => {
    render(<Navbar />);
    fireEvent.click(screen.getByRole("button", { name: "Open menu" }));
    expect(screen.getByRole("button", { name: "Close menu" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.getByRole("button", { name: "Open menu" })).toHaveAttribute(
      "aria-expanded",
      "false",
    );
  });

  it("follows operating system changes without a reload in system mode", async () => {
    const changeSystemTheme = mockSystemTheme();
    render(<Navbar />);
    await screen.findByRole("button", { name: /current: system/ });

    // The button can render before the effect that subscribes to the media
    // query has run. A change fired in that gap is still picked up when the
    // subscription syncs, so wait for the class instead of asserting at once.
    changeSystemTheme(true);
    await waitFor(() =>
      expect(document.documentElement).toHaveClass("dark"),
    );

    changeSystemTheme(false);
    expect(document.documentElement).not.toHaveClass("dark");
  });

  it("ignores operating system changes in manual modes and resumes following them in system mode", async () => {
    const changeSystemTheme = mockSystemTheme();
    render(<Navbar />);
    const button = await screen.findByRole("button", {
      name: /current: system/,
    });

    fireEvent.click(button);
    expect(button).toHaveAccessibleName(/current: light/);
    changeSystemTheme(true);
    expect(document.documentElement).not.toHaveClass("dark");

    fireEvent.click(button);
    expect(button).toHaveAccessibleName(/current: dark/);
    changeSystemTheme(false);
    expect(document.documentElement).toHaveClass("dark");
    changeSystemTheme(true);

    fireEvent.click(button);
    expect(button).toHaveAccessibleName(/current: system/);
    expect(document.documentElement).toHaveClass("dark");

    changeSystemTheme(false);
    expect(document.documentElement).not.toHaveClass("dark");
  });
});
