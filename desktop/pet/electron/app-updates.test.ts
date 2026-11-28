import { EventEmitter } from "node:events";

import { describe, expect, it, vi } from "vitest";

import type { AppUpdateStatus } from "../src/shared/contracts";
import { AppUpdates, macInstallBlocker, type UpdaterBackend } from "./app-updates";

class FakeBackend extends EventEmitter implements UpdaterBackend {
  autoDownload = true;
  autoInstallOnAppQuit = true;
  installs: Array<[boolean | undefined, boolean | undefined]> = [];
  next: (() => void) | null = null;
  checkForUpdates = vi.fn(async () => { this.next?.(); });
  quitAndInstall(isSilent?: boolean, isForceRunAfter?: boolean): void { this.installs.push([isSilent, isForceRunAfter]); }
}

function setup(installsInPlace = true) {
  const backend = new FakeBackend();
  const published: AppUpdateStatus[] = [];
  const updates = new AppUpdates({ currentVersion: "0.1.1", backend, installsInPlace, publish: (status) => published.push(status) });
  return { backend, updates, published };
}

describe("app updates", () => {
  it("downloads a newer version in the background and installs it only when asked", async () => {
    const { backend, updates } = setup();
    expect(backend.autoDownload).toBe(true);
    expect(backend.autoInstallOnAppQuit).toBe(true);
    backend.next = () => {
      backend.emit("checking-for-update");
      backend.emit("update-available", { version: "0.1.2" });
      backend.emit("download-progress", { percent: 41.7 });
    };
    await updates.check(false);
    expect(updates.status()).toEqual({ state: "downloading", currentVersion: "0.1.1", version: "0.1.2", percent: 41 });
    expect(updates.canInstall()).toBe(false);
    updates.installNow();
    expect(backend.installs).toEqual([]);

    backend.emit("update-downloaded", { version: "0.1.2" });
    expect(updates.status()).toEqual({ state: "ready", currentVersion: "0.1.1", version: "0.1.2" });
    await updates.check(true);
    expect(backend.checkForUpdates).toHaveBeenCalledTimes(1);
    updates.installNow();
    expect(backend.installs).toEqual([[true, true]]);
  });

  it("only announces a new version where the app cannot replace itself yet", async () => {
    const { backend, updates } = setup(false);
    expect(backend.autoDownload).toBe(false);
    expect(backend.autoInstallOnAppQuit).toBe(false);
    backend.next = () => backend.emit("update-available", { version: "0.1.2" });
    await updates.check();
    expect(updates.status()).toEqual({ state: "available", currentVersion: "0.1.1", version: "0.1.2" });
    expect(updates.canInstall()).toBe(false);
  });

  it("stays quiet when a background check fails, but says so when the user asked", async () => {
    const { backend, updates } = setup();
    backend.next = () => { backend.emit("checking-for-update"); backend.emit("error", new Error("offline")); };
    await updates.check(false);
    expect(updates.status().state).toBe("idle");
    await updates.check(true);
    expect(updates.status()).toMatchObject({ state: "error", message: "检查或下载更新没成功，请检查网络后再试" });
  });

  it("reports a failed download even from a background check", async () => {
    const { backend, updates } = setup();
    backend.next = () => { backend.emit("update-available", { version: "0.1.2" }); backend.emit("error", new Error("reset")); };
    await updates.check(false);
    expect(updates.status().state).toBe("error");
  });

  it("says when updates are latest, and when this copy cannot update", async () => {
    const { backend, updates } = setup();
    backend.next = () => backend.emit("update-not-available");
    expect((await updates.check()).state).toBe("latest");
    const dev = new AppUpdates({ currentVersion: "0.1.1", backend: null, unavailableReason: "开发版不检查更新", installsInPlace: true, publish: () => undefined });
    expect(dev.status()).toEqual({ state: "unavailable", currentVersion: "0.1.1", message: "开发版不检查更新" });
    expect((await dev.check()).state).toBe("unavailable");
  });

  it("checks a minute after launch and then every six hours", () => {
    vi.useFakeTimers();
    try {
      const { backend, updates } = setup();
      updates.start();
      updates.start();
      vi.advanceTimersByTime(59_000);
      expect(backend.checkForUpdates).not.toHaveBeenCalled();
      vi.advanceTimersByTime(1_000);
      expect(backend.checkForUpdates).toHaveBeenCalledTimes(1);
      vi.advanceTimersByTime(6 * 60 * 60_000);
      expect(backend.checkForUpdates).toHaveBeenCalledTimes(2);
      updates.dispose();
      vi.advanceTimersByTime(6 * 60 * 60_000);
      expect(backend.checkForUpdates).toHaveBeenCalledTimes(2);
    } finally {
      vi.useRealTimers();
    }
  });

  it("asks to move the app out of the disk image or Downloads first", () => {
    expect(macInstallBlocker("/Applications/tulpa.app")).toBeNull();
    expect(macInstallBlocker("/Users/me/Applications/tulpa.app")).toBeNull();
    expect(macInstallBlocker("/Volumes/tulpa/tulpa.app")).toContain("应用程序");
    expect(macInstallBlocker("/private/var/folders/x/T/AppTranslocation/ABC/d/tulpa.app")).toContain("应用程序");
  });
});
