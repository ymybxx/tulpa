import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { stat, writeFile } from "node:fs/promises";
import path from "node:path";

/**
 * The latest-mac.yml / latest.yml that installed copies read to learn about a
 * release. Our builds skip electron-builder's own publishing (the macOS app is
 * signed, notarized and zipped by release-mac.sh), so the manifest is written
 * here from the files that are actually uploaded. The first file is the one
 * the updater downloads.
 */
export interface ManifestFile {
  name: string;
  sha512: string;
  size: number;
}

export function updateManifest(version: string, files: ManifestFile[], releaseDate: Date): string {
  if (!/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/.test(version)) throw new Error(`版本号不合法：${version}`);
  if (files.length === 0) throw new Error("至少需要一个安装文件");
  for (const file of files) {
    if (!/^[\w.-]+$/.test(file.name)) throw new Error(`文件名会被 GitHub 改写，请只用字母、数字、点和横线：${file.name}`);
  }
  const [main] = files;
  return [
    `version: ${version}`,
    "files:",
    ...files.flatMap((file) => [`  - url: ${file.name}`, `    sha512: ${file.sha512}`, `    size: ${file.size}`]),
    `path: ${main!.name}`,
    `sha512: ${main!.sha512}`,
    `releaseDate: '${releaseDate.toISOString()}'`,
    "",
  ].join("\n");
}

export async function describeFile(filePath: string): Promise<ManifestFile> {
  const hash = createHash("sha512");
  await new Promise<void>((resolve, reject) => {
    createReadStream(filePath).on("data", (chunk) => hash.update(chunk)).on("end", resolve).on("error", reject);
  });
  return { name: path.basename(filePath), sha512: hash.digest("base64"), size: (await stat(filePath)).size };
}

export async function writeUpdateManifest(output: string, version: string, filePaths: string[], releaseDate = new Date()): Promise<void> {
  const files = [];
  for (const filePath of filePaths) files.push(await describeFile(filePath));
  await writeFile(output, updateManifest(version, files, releaseDate), "utf8");
}
