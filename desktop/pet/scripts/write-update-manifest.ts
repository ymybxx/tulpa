// Usage: vite-node scripts/write-update-manifest.ts <output.yml> <main file> [other files...]
// The version is read from package.json, the same one the installers carry.
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { writeUpdateManifest } from "./update-manifest";

const [output, ...files] = process.argv.slice(2);
if (!output || files.length === 0) {
  console.error("用法：write-update-manifest.ts <输出的 yml> <安装文件> [其他文件...]");
  process.exit(1);
}
const petRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const { version } = JSON.parse(await readFile(path.join(petRoot, "package.json"), "utf8")) as { version: string };
await writeUpdateManifest(output, version, files);
console.log(`更新清单已写入：${output}（${version}）`);
