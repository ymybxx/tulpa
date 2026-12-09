import { EventEmitter } from "node:events";

import { describe, expect, it, vi } from "vitest";

import type { AppUpdateStatus } from "../src/shared/contracts";
import { AppUpdates, macInstallBlocker, releasePageUrl, type DownloadToken, type UpdaterBackend } from "./app-updates";

class FakeBackend extends EventEmitter implements UpdaterBackend {
  autoDownload = true;
  autoInstallOnAppQuit = true;
  installs: Array<[boolean | undefined, boolean | undefined]> = [];
  next: (() => void) | null = null;
  nextDownload: ((token?: DownloadToken) => void | Promise<void>) | null = null;
  checkForUpdates = vi.fn(async () => { this.next?.(); });
  downloadUpdate = vi.fn(async (token?: DownloadToken) => { await this.nextDownload?.(token); });
  quitAndInstall(isSilent?: boolean, isForceRunAfter?: boolean): void { this.installs.push([isSilent, isForceRunAfter]); }
}

function setup(installsInPlace = true) {
  const backend = new FakeBackend();
  const published: AppUpdateStatus[] = [];
  const updates = new AppUpdates({ currentVersion: "0.1.1", backend, installsInPlace, publish: (status) => published.push(status) });
  return { backend, updates, published };
}

describe("app updates", () => {
  it("announces a newer version without auto-downloading, then downloads and installs only when asked", async () => {
    const { backend, updates } = setup();
    expect(backend.autoDownload).toBe(false);
    expect(backend.autoInstallOnAppQuit).toBe(true);
    backend.next = () => {
      backend.emit("checking-for-update");
      backend.emit("update-available", { version: "0.1.2" });
    };
    await updates.check(false);
    expect(updates.status()).toEqual({ state: "available", currentVersion: "0.1.1", version: "0.1.2", canDownload: true });
    expect(backend.downloadUpdate).not.toHaveBeenCalled();
    expect(updates.canInstall()).toBe(false);
    updates.installNow();
    expect(backend.installs).toEqual([]);

    backend.nextDownload = () => {
      backend.emit("download-progress", { percent: 41.7, transferred: 2_400_000, total: 5_800_000, bytesPerSecond: 320_000 });
    };
    await updates.download();
    expect(backend.downloadUpdate).toHaveBeenCalledTimes(1);
    expect(updates.status()).toEqual({
      state: "downloading",
      currentVersion: "0.1.1",
      version: "0.1.2",
      canDownload: true,
      percent: 41,
      transferred: 2_400_000,
      total: 5_800_000,
      bytesPerSecond: 320_000,
    });

    backend.emit("update-downloaded", { version: "0.1.2" });
    expect(updates.status()).toEqual({ state: "ready", currentVersion: "0.1.1", version: "0.1.2" });
    await updates.check(true);
    expect(backend.checkForUpdates).toHaveBeenCalledTimes(1);
    updates.installNow();
    expect(backend.installs).toEqual([[true, true]]);
  });

  it("cancels an active download and returns to the available state", async () => {
    const { backend, updates } = setup();
    backend.next = () => backend.emit("update-available", { version: "0.1.2" });
    await updates.check();
    let cancelled = false;
    let finishDownload!: () => void;
    backend.nextDownload = (token) => new Promise<void>((resolve) => {
      finishDownload = resolve;
      if (token) {
        const original = token.cancel.bind(token);
        token.cancel = () => {
          cancelled = true;
          original();
          backend.emit("error", new Error("cancelled"));
          resolve();
        };
      }
    });
    const downloading = updates.download();
    expect(updates.status().state).toBe("downloading");
    expect(updates.cancelDownload()).toEqual({ state: "available", currentVersion: "0.1.1", version: "0.1.2", canDownload: true });
    expect(cancelled).toBe(true);
    finishDownload();
    await downloading;
    expect(updates.status()).toEqual({ state: "available", currentVersion: "0.1.1", version: "0.1.2", canDownload: true });
  });

  it("only announces a new version where the app cannot replace itself yet", async () => {
    const { backend, updates } = setup(false);
    expect(backend.autoDownload).toBe(false);
    expect(backend.autoInstallOnAppQuit).toBe(false);
    backend.next = () => backend.emit("update-available", { version: "0.1.2" });
    await updates.check();
    expect(updates.status()).toEqual({ state: "available", currentVersion: "0.1.1", version: "0.1.2", canDownload: false });
    await updates.download();
    expect(backend.downloadUpdate).not.toHaveBeenCalled();
    expect(updates.canInstall()).toBe(false);
  });

  it("stays quiet when a background check fails, but says so when the user asked", async () => {
    const { backend, updates } = setup();
    backend.next = () => { backend.emit("checking-for-update"); backend.emit("error", new Error("offline")); };
    await updates.check(false);
    expect(updates.status().state).toBe("idle");
    await updates.check(true);
    expect(updates.status()).toMatchObject({ state: "error", message: "检查更新没成功，请检查网络后再试" });
  });

  it("reports a failed download and allows retrying it", async () => {
    const { backend, updates } = setup();
    backend.next = () => backend.emit("update-available", { version: "0.1.2" });
    await updates.check(false);
    backend.nextDownload = () => { backend.emit("error", new Error("reset")); };
    await updates.download();
    expect(updates.status()).toEqual({
      state: "error",
      currentVersion: "0.1.1",
      version: "0.1.2",
      canDownload: true,
      message: "下载更新没成功，请检查网络后再试",
    });
    backend.nextDownload = () => { backend.emit("update-downloaded", { version: "0.1.2" }); };
    await updates.download();
    expect(updates.status()).toEqual({ state: "ready", currentVersion: "0.1.1", version: "0.1.2" });
  });

  it("says when updates are latest, and when this copy cannot update", async () => {
    const { backend, updates } = setup();
    backend.next = () => backend.emit("update-not-available");
    expect((await updates.check()).state).toBe("latest");
    const dev = new AppUpdates({ currentVersion: "0.1.1", backend: null, unavailableReason: "开发版不检查更新", installsInPlace: true, publish: () => undefined });
    expect(dev.status()).toEqual({ state: "unavailable", currentVersion: "0.1.1", message: "开发版不检查更新" });
    expect((await dev.check()).state).toBe("unavailable");
    expect(releasePageUrl("0.1.4")).toBe("https://github.com/ymybxx/tulpa/releases/tag/v0.1.4");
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

  it("waits on macOS until the installer has the download before offering to restart", async () => {
    const backend = new FakeBackend();
    const updates = new AppUpdates({ currentVersion: "0.1.1", backend, installsInPlace: true, waitsForInstaller: true, publish: () => undefined });
    backend.next = () => backend.emit("update-available", { version: "0.1.2" });
    await updates.check();
    backend.nextDownload = () => { backend.emit("update-downloaded", { version: "0.1.2" }); };
    await updates.download();
    expect(updates.status()).toEqual({ state: "downloading", currentVersion: "0.1.1", version: "0.1.2", canDownload: true, percent: 100, preparing: true });
    expect(updates.canInstall()).toBe(false);
    expect(updates.cancelDownload().state).toBe("downloading");
    updates.installNow();
    expect(backend.installs).toEqual([]);
    updates.installerReady();
    expect(updates.status()).toEqual({ state: "ready", currentVersion: "0.1.1", version: "0.1.2" });
    updates.installNow();
    expect(backend.installs).toEqual([[true, true]]);
  });

  it("says when the installer could not prepare the download", async () => {
    const backend = new FakeBackend();
    const updates = new AppUpdates({ currentVersion: "0.1.1", backend, installsInPlace: true, waitsForInstaller: true, publish: () => undefined });
    backend.next = () => backend.emit("update-available", { version: "0.1.2" });
    await updates.check();
    backend.nextDownload = () => { backend.emit("update-downloaded", { version: "0.1.2" }); backend.emit("error", new Error("signature")); };
    await updates.download();
    expect(updates.status()).toMatchObject({ state: "error", version: "0.1.2", canDownload: true, message: "准备安装没成功，请重新下载" });
  });
});
