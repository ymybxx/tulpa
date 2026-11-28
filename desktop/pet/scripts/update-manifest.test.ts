import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import { checkUpdateManifest, updateManifest, writeUpdateManifest } from "./update-manifest";

let dir: string | null = null;
afterEach(async () => { if (dir) await rm(dir, { recursive: true, force: true }); dir = null; });

describe("update manifest", () => {
  it("lists the download first, with the sha512 and size the updater checks", async () => {
    dir = await mkdtemp(path.join(tmpdir(), "manifest-"));
    const zip = path.join(dir, "tulpa-0.1.2-arm64-mac.zip");
    const dmg = path.join(dir, "tulpa-0.1.2-arm64.dmg");
    await writeFile(zip, "zip bytes");
    await writeFile(dmg, "dmg bytes!");
    const output = path.join(dir, "latest-mac.yml");
    await writeUpdateManifest(output, "0.1.2", [zip, dmg], new Date("2026-11-28T00:00:00Z"));
    const sha = createHash("sha512").update("zip bytes").digest("base64");
    expect(await readFile(output, "utf8")).toBe([
      "version: 0.1.2",
      "files:",
      "  - url: tulpa-0.1.2-arm64-mac.zip",
      `    sha512: ${sha}`,
      "    size: 9",
      "  - url: tulpa-0.1.2-arm64.dmg",
      `    sha512: ${createHash("sha512").update("dmg bytes!").digest("base64")}`,
      "    size: 10",
      "path: tulpa-0.1.2-arm64-mac.zip",
      `sha512: ${sha}`,
      "releaseDate: '2026-11-28T00:00:00.000Z'",
      "",
    ].join("\n"));
  });

  it("refuses names GitHub would rewrite and malformed versions", () => {
    const file = { name: "tulpa 0.1.2.zip", sha512: "x", size: 1 };
    expect(() => updateManifest("0.1.2", [file], new Date())).toThrow("GitHub");
    expect(() => updateManifest("v0.1.2", [{ ...file, name: "a.zip" }], new Date())).toThrow("版本号");
    expect(() => updateManifest("0.1.2", [], new Date())).toThrow();
  });

  it("finds files that no longer match what the manifest promises", async () => {
    dir = await mkdtemp(path.join(tmpdir(), "manifest-"));
    const zip = path.join(dir, "tulpa-0.1.2-arm64-mac.zip");
    const dmg = path.join(dir, "tulpa-0.1.2-arm64.dmg");
    await writeFile(zip, "zip bytes");
    await writeFile(dmg, "dmg bytes!");
    const output = path.join(dir, "latest-mac.yml");
    await writeUpdateManifest(output, "0.1.2", [zip, dmg]);
    expect(await checkUpdateManifest(output, dir, "0.1.2")).toEqual([]);
    expect(await checkUpdateManifest(output, dir, "0.1.3")).toEqual(["清单版本是 0.1.2，应为 0.1.3"]);
    await writeFile(zip, "zip bytez");
    await rm(dmg);
    expect(await checkUpdateManifest(output, dir, "0.1.2")).toEqual([
      "tulpa-0.1.2-arm64-mac.zip 与清单不符",
      "缺少 tulpa-0.1.2-arm64.dmg",
    ]);
  });
});
