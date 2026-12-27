import { act, renderHook } from "@testing-library/react";
import { expect, it } from "vitest";
import { secureGet, secureRemove, secureSet } from "@/lib/secureStorage";
import { STORAGE_KEYS } from "@/lib/storageKeys";
import { useAppData } from "./useAppData";

const key = STORAGE_KEYS.PROFILE;
const original = { name: "Example", email: "person@example.org", skills: ["Go"] };

it.each(["changed", "removed"])("does not overwrite a profile %s since analysis", (state) => {
  secureSet(key, original);
  const { result } = renderHook(useAppData);
  const newer = { ...original, name: "Updated", skills: ["Go", "Rust"] };
  if (state === "changed") secureSet(key, newer);
  else secureRemove(key);

  act(() => {
    expect(result.current.updateProfile({ ...original, summary: "Draft" })).toBe("stale");
  });
  expect(secureGet(key)).toEqual(state === "changed" ? newer : null);
});

it("accepts successive edits from the same profile", () => {
  secureSet(key, original);
  const { result } = renderHook(useAppData);
  const edited = { ...original, summary: "Reviewed" };
  act(() => { expect(result.current.updateProfile(edited)).toBe("saved"); });
  const final = { ...edited, skills: ["Go", "SQL"] };
  act(() => { expect(result.current.updateProfile(final)).toBe("saved"); });
  expect(secureGet(key)).toEqual(final);
});
