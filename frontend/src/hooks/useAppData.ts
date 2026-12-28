"use client";

import { useState, useEffect } from "react";
import { secureGet, secureSet } from "@/lib/secureStorage";
import { STORAGE_KEYS } from "@/lib/storageKeys";
import { JobData, ProfileData } from "@/types/shared";

export function useAppData() {
  const [currentJob, setCurrentJob] = useState<JobData | null>(null);
  const [profile, setProfile] = useState<ProfileData | null>(null);
  const [isLoading, setIsLoading] = useState(true);

  useEffect(() => {
    const loadData = () => {
      const savedJob = secureGet<JobData>(STORAGE_KEYS.CURRENT_JOB_FOR_RESUME);
      if (savedJob) setCurrentJob(savedJob);

      const savedProfile = secureGet<ProfileData>(STORAGE_KEYS.PROFILE);
      if (savedProfile) setProfile(savedProfile);

      setIsLoading(false);
    };
    loadData();
  }, []);

  const updateProfile = (newProfile: ProfileData): "saved" | "stale" | "failed" => {
    // Another tab may have saved or removed the profile while suggestions were open.
    const saved = secureGet<ProfileData>(STORAGE_KEYS.PROFILE);
    if (!saved || JSON.stringify(saved) !== JSON.stringify(profile)) return "stale";
    if (!secureSet(STORAGE_KEYS.PROFILE, newProfile)) return "failed";
    setProfile(newProfile);
    return "saved";
  };

  return { currentJob, profile, isLoading, updateProfile };
}
