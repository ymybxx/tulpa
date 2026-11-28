// Usage: vite-node scripts/check-update-manifest.ts <manifest.yml> <directory with the listed files>
// Fails when the manifest does not describe those files for the version in package.json.
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { checkUpdateManifest } from "./update-manifest";

const [manifest, directory] = process.argv.slice(2);
if (!manifest || !directory) {
  console.error("用法：check-update-manifest.ts <更新清单> <文件所在目录>");
  process.exit(1);
}
const petRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const { version } = JSON.parse(await readFile(path.join(petRoot, "package.json"), "utf8")) as { version: string };
const problems = await checkUpdateManifest(manifest, directory, version);
if (problems.length > 0) {
  console.error(`更新清单有问题：${manifest}\n${problems.join("\n")}`);
  process.exit(1);
}
console.log(`更新清单与文件一致：${manifest}（${version}）`);
