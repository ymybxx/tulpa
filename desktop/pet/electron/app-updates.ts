import { CancellationToken } from "electron-updater";
import type { AppUpdateStatus } from "../src/shared/contracts";

/** Where released builds look for new versions. */
export const UPDATE_REPOSITORY = { owner: "ymybxx", repo: "tulpa" } as const;
export const RELEASES_PAGE = `https://github.com/${UPDATE_REPOSITORY.owner}/${UPDATE_REPOSITORY.repo}/releases/latest`;

export function releasePageUrl(version?: string): string {
  return version && /^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(version)
    ? `https://github.com/${UPDATE_REPOSITORY.owner}/${UPDATE_REPOSITORY.repo}/releases/tag/v${version}`
    : RELEASES_PAGE;
}

const FIRST_CHECK_DELAY_MS = 60_000;
const CHECK_INTERVAL_MS = 6 * 60 * 60_000;

export interface DownloadToken {
  cancel(): void;
}

/** The part of electron-updater's AppUpdater this module drives. */
export interface UpdaterBackend {
  autoDownload: boolean;
  autoInstallOnAppQuit: boolean;
  checkForUpdates(): Promise<unknown>;
  downloadUpdate?(cancellationToken?: CancellationToken): Promise<unknown>;
  quitAndInstall(isSilent?: boolean, isForceRunAfter?: boolean): void;
  on(event: string, listener: (...args: any[]) => void): unknown;
}

export interface AppUpdatesOptions {
  currentVersion: string;
  /** Null when this copy cannot update itself (dev build, read-only location); the reason says why. */
  backend: UpdaterBackend | null;
  unavailableReason?: string;
  /** macOS downloads and installs in place when asked; elsewhere the release page is opened. */
  installsInPlace: boolean;
  publish(status: AppUpdateStatus): void;
  /**
   * macOS: the backend reports a finished download before Squirrel has
   * unpacked and verified it, and installing before then hangs. When set, the
   * update becomes ready only once installerReady() says Squirrel has it.
   */
  waitsForInstaller?: boolean;
  createToken?: () => DownloadToken;
  timers?: { setTimeout: typeof setTimeout; setInterval: typeof setInterval; clearTimeout: typeof clearTimeout; clearInterval: typeof clearInterval };
}

/**
 * Checks for a newer release in the background without downloading anything on
 * its own. When a new version exists, it is announced first; downloading starts
 * only when the user clicks Download, and installs when they ask or quit.
 */
export class AppUpdates {
  private current: AppUpdateStatus;
  private availableVersion: string | undefined;
  private downloadToken: DownloadToken | null = null;
  private cancelling = false;
  private downloadedVersion: string | undefined;
  private installerPrepared = false;
  private manual = false;
  private firstCheck: ReturnType<typeof setTimeout> | null = null;
  private periodic: ReturnType<typeof setInterval> | null = null;

  constructor(private readonly options: AppUpdatesOptions) {
    const { backend, currentVersion } = options;
    this.current = backend
      ? { state: "idle", currentVersion }
      : { state: "unavailable", currentVersion, message: options.unavailableReason ?? "" };
    if (!backend) return;
    backend.autoDownload = false;
    backend.autoInstallOnAppQuit = options.installsInPlace;
    backend.on("checking-for-update", () => this.set({ state: "checking", currentVersion }));
    backend.on("update-not-available", () => {
      this.availableVersion = undefined;
      this.set({ state: "latest", currentVersion });
    });
    backend.on("update-available", (info: { version?: string }) => {
      this.availableVersion = info?.version;
      this.set({
        state: "available",
        currentVersion,
        version: info?.version,
        canDownload: options.installsInPlace,
      });
    });
    backend.on("download-progress", (progress: {
      percent?: number; transferred?: number; total?: number; bytesPerSecond?: number;
    }) => {
      if (this.current.state !== "downloading") return;
      this.set({
        ...this.current,
        percent: Math.floor(progress?.percent ?? 0),
        transferred: progress?.transferred,
        total: progress?.total,
        bytesPerSecond: progress?.bytesPerSecond,
      });
    });
    backend.on("update-downloaded", (info: { version?: string }) => {
      this.downloadToken = null;
      this.cancelling = false;
      this.downloadedVersion = info?.version ?? this.availableVersion ?? "";
      if (!options.waitsForInstaller || this.installerPrepared) {
        this.set({ state: "ready", currentVersion, version: this.downloadedVersion || undefined });
        return;
      }
      this.set({
        state: "downloading",
        currentVersion,
        version: this.downloadedVersion || undefined,
        canDownload: true,
        percent: 100,
        preparing: true,
      });
    });
    backend.on("update-cancelled", () => {
      this.downloadToken = null;
      this.cancelling = false;
      this.restoreAvailable();
    });
    backend.on("error", () => {
      if (this.cancelling) {
        this.cancelling = false;
        this.restoreAvailable();
        return;
      }
      this.downloadToken = null;
      // A background check that fails (offline, GitHub unreachable) stays quiet;
      // a download that was under way, or a check the user asked for, says so.
      if (this.current.state === "downloading") {
        this.set({
          state: "error",
          currentVersion,
          version: this.availableVersion,
          canDownload: options.installsInPlace,
          message: this.current.preparing ? "准备安装没成功，请重新下载" : "下载更新没成功，请检查网络后再试",
        });
      } else if (this.manual) {
        this.set({ state: "error", currentVersion, message: "检查更新没成功，请检查网络后再试" });
      } else if (this.current.state === "checking") {
        this.set({ state: "idle", currentVersion });
      }
    });
  }

  status(): AppUpdateStatus {
    return this.current;
  }

  start(): void {
    if (!this.options.backend || this.firstCheck) return;
    const timers = this.options.timers ?? { setTimeout, setInterval, clearTimeout, clearInterval };
    this.firstCheck = timers.setTimeout(() => void this.check(false), FIRST_CHECK_DELAY_MS);
    this.periodic = timers.setInterval(() => void this.check(false), CHECK_INTERVAL_MS);
  }

  /** A check the user asked for reports failures; background checks do not. */
  async check(manual = true): Promise<AppUpdateStatus> {
    const backend = this.options.backend;
    // Nothing to do once a version is downloaded, being downloaded or announced.
    if (!backend || ["checking", "downloading", "ready", "available"].includes(this.current.state)) return this.current;
    this.manual = manual;
    try {
      await backend.checkForUpdates();
    } catch {
      // Reported through the "error" event.
    } finally {
      this.manual = false;
    }
    return this.current;
  }

  /** Starts downloading an already-found update only when the user asks. */
  async download(): Promise<AppUpdateStatus> {
    const backend = this.options.backend;
    const version = this.current.version ?? this.availableVersion;
    const canRetryDownload = this.current.state === "error" && Boolean(version);
    if (!backend?.downloadUpdate || !this.options.installsInPlace || (this.current.state !== "available" && !canRetryDownload)) {
      return this.current;
    }
    const token = (this.options.createToken ?? (() => new CancellationToken()))();
    this.downloadToken = token;
    this.cancelling = false;
    this.downloadedVersion = undefined;
    this.installerPrepared = false;
    this.set({
      state: "downloading",
      currentVersion: this.options.currentVersion,
      version,
      canDownload: true,
      percent: 0,
      transferred: 0,
    });
    try {
      await backend.downloadUpdate(token as CancellationToken);
    } catch {
      if (this.cancelling) {
        this.cancelling = false;
        this.restoreAvailable();
      } else if (this.current.state === "downloading") {
        this.downloadToken = null;
        this.set({
          state: "error",
          currentVersion: this.options.currentVersion,
          version: this.availableVersion,
          canDownload: this.options.installsInPlace,
          message: this.current.preparing ? "准备安装没成功，请重新下载" : "下载更新没成功，请检查网络后再试",
        });
      }
    }
    return this.current;
  }

  /** Squirrel has unpacked and verified the download; installing now is immediate. */
  installerReady(): void {
    this.installerPrepared = true;
    if (this.downloadedVersion === undefined) return;
    this.set({ state: "ready", currentVersion: this.options.currentVersion, version: this.downloadedVersion || undefined });
  }

  cancelDownload(): AppUpdateStatus {
    // Once downloaded, Squirrel's preparation cannot be cancelled.
    if (this.current.state !== "downloading" || this.current.preparing) return this.current;
    const token = this.downloadToken;
    this.downloadToken = null;
    this.cancelling = Boolean(token);
    token?.cancel();
    this.restoreAvailable();
    return this.current;
  }

  canInstall(): boolean {
    return this.current.state === "ready";
  }

  /** Call once the app has shut its own windows and services down. */
  installNow(): void {
    if (!this.options.backend || !this.canInstall()) return;
    this.options.backend.quitAndInstall(true, true);
  }

  dispose(): void {
    const timers = this.options.timers ?? { setTimeout, setInterval, clearTimeout, clearInterval };
    if (this.firstCheck) timers.clearTimeout(this.firstCheck);
    if (this.periodic) timers.clearInterval(this.periodic);
    this.firstCheck = null;
    this.periodic = null;
  }

  private restoreAvailable(): void {
    if (!this.availableVersion) {
      this.set({ state: "idle", currentVersion: this.options.currentVersion });
      return;
    }
    this.set({
      state: "available",
      currentVersion: this.options.currentVersion,
      version: this.availableVersion,
      canDownload: this.options.installsInPlace,
    });
  }

  private set(status: AppUpdateStatus): void {
    this.current = status;
    this.options.publish(status);
  }
}

/**
 * Why a packaged macOS app cannot replace itself, or null when it can:
 * opened straight from the DMG, or run from a randomized read-only
 * location because it was never moved out of Downloads.
 */
export function macInstallBlocker(bundlePath: string): string | null {
  if (bundlePath.startsWith("/Volumes/") || bundlePath.includes("/AppTranslocation/")) {
    return "把 tulpa 拖进「应用程序」文件夹再打开，才能自动更新";
  }
  return null;
}
