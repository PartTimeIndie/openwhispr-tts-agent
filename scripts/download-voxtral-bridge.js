#!/usr/bin/env node
const fs = require("fs");
const path = require("path");
const {
  downloadFile,
  extractArchive,
  findBinaryInDir,
  parseArgs,
  setExecutable,
  cleanupFiles,
  fetchLatestRelease,
} = require("./lib/download-utils");

const REPO = "parttimeindie/openwhispr-tts-agent";

// Version can be pinned via environment variable for reproducible builds
const VERSION_OVERRIDE = process.env.VOXTRAL_BRIDGE_VERSION || null;

const BINARIES = {
  "win32-x64": {
    archiveName: "voxtral-bridge-win32-x64.zip",
    binaryName: "voxtral-bridge.exe",
    outputName: "voxtral-bridge-win32-x64.exe",
  },
  "linux-x64": {
    archiveName: "voxtral-bridge-linux-x64.tar.gz",
    binaryName: "voxtral-bridge",
    outputName: "voxtral-bridge-linux-x64",
  },
  "darwin-arm64": {
    archiveName: "voxtral-bridge-darwin-arm64.tar.gz",
    binaryName: "voxtral-bridge",
    outputName: "voxtral-bridge-darwin-arm64",
  },
  "darwin-x64": {
    archiveName: "voxtral-bridge-darwin-x64.tar.gz",
    binaryName: "voxtral-bridge",
    outputName: "voxtral-bridge-darwin-x64",
  },
};

const BIN_DIR = path.join(__dirname, "..", "resources", "bin");

// Cache the release info to avoid multiple API calls
let cachedRelease = null;

async function getRelease() {
  if (cachedRelease) return cachedRelease;

  if (VERSION_OVERRIDE) {
    cachedRelease = await fetchLatestRelease(REPO, { tagPrefix: VERSION_OVERRIDE });
  } else {
    cachedRelease = await fetchLatestRelease(REPO, { tagPrefix: "voxtral-bridge-v" });
  }
  return cachedRelease;
}

function getDownloadUrl(release, archiveName) {
  const asset = release?.assets?.find((a) => a.name === archiveName);
  return asset?.url || null;
}

async function downloadBinary(platformArch, config, release, isForce = false) {
  if (!config) {
    console.log(`  [voxtral-bridge] ${platformArch}: Not supported`);
    return false;
  }

  const outputPath = path.join(BIN_DIR, config.outputName);

  if (fs.existsSync(outputPath) && !isForce) {
    console.log(`  [voxtral-bridge] ${platformArch}: Already exists (use --force to re-download)`);
    return true;
  }

  const url = getDownloadUrl(release, config.archiveName);
  if (!url) {
    console.error(
      `  [voxtral-bridge] ${platformArch}: Asset ${config.archiveName} not found in release`
    );
    return false;
  }
  console.log(`  [voxtral-bridge] ${platformArch}: Downloading from ${url}`);

  const archivePath = path.join(BIN_DIR, config.archiveName);

  try {
    await downloadFile(url, archivePath);

    const extractDir = path.join(BIN_DIR, `temp-voxtral-bridge-${platformArch}`);
    fs.mkdirSync(extractDir, { recursive: true });
    await extractArchive(archivePath, extractDir);

    const binaryPath = findBinaryInDir(extractDir, config.binaryName);
    if (binaryPath) {
      fs.copyFileSync(binaryPath, outputPath);
      setExecutable(outputPath);
      console.log(`  [voxtral-bridge] ${platformArch}: Extracted to ${config.outputName}`);
    } else {
      console.error(
        `  [voxtral-bridge] ${platformArch}: Binary "${config.binaryName}" not found in archive`
      );
      return false;
    }

    fs.rmSync(extractDir, { recursive: true, force: true });
    if (fs.existsSync(archivePath)) fs.unlinkSync(archivePath);
    return true;
  } catch (error) {
    console.error(`  [voxtral-bridge] ${platformArch}: Failed - ${error.message}`);
    if (fs.existsSync(archivePath)) fs.unlinkSync(archivePath);
    return false;
  }
}

async function main() {
  if (VERSION_OVERRIDE) {
    console.log(`\n[voxtral-bridge] Using pinned version: ${VERSION_OVERRIDE}`);
  } else {
    console.log("\n[voxtral-bridge] Fetching latest release...");
  }
  const release = await getRelease();

  if (!release) {
    console.log(
      "[voxtral-bridge] No release found — this is expected if no bridge binary has been published yet."
    );
    console.log(
      "[voxtral-bridge] To run locally, use: cd voxtral-bridge && pip install -r requirements.txt && python server.py"
    );
    return;
  }

  console.log(`\nDownloading voxtral-bridge binaries (${release.tag})...\n`);

  fs.mkdirSync(BIN_DIR, { recursive: true });

  const args = parseArgs();

  if (args.isCurrent) {
    if (!BINARIES[args.platformArch]) {
      console.log(`[voxtral-bridge] Unsupported platform/arch: ${args.platformArch} — skipping`);
      return;
    }

    console.log(`Downloading for target platform (${args.platformArch}):`);
    const ok = await downloadBinary(
      args.platformArch,
      BINARIES[args.platformArch],
      release,
      args.isForce
    );
    if (!ok) {
      console.log(`[voxtral-bridge] Failed to download for ${args.platformArch} — bridge will not be available`);
      return;
    }

    if (args.shouldCleanup) {
      cleanupFiles(BIN_DIR, "voxtral-bridge", `voxtral-bridge-${args.platformArch}`);
    }
  } else {
    console.log("Downloading binaries for all platforms:");
    for (const platformArch of Object.keys(BINARIES)) {
      await downloadBinary(platformArch, BINARIES[platformArch], release, args.isForce);
    }
  }

  console.log("\n---");

  const files = fs.readdirSync(BIN_DIR).filter((f) => f.startsWith("voxtral-bridge"));
  if (files.length > 0) {
    console.log("Available voxtral-bridge binaries:\n");
    files.forEach((f) => {
      const stats = fs.statSync(path.join(BIN_DIR, f));
      console.log(`  - ${f} (${Math.round(stats.size / 1024 / 1024)}MB)`);
    });
  } else {
    console.log("No binaries downloaded. Run the bridge from source instead:");
    console.log("  cd voxtral-bridge && python server.py");
  }
}

main().catch(console.error);
