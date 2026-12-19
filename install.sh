#!/usr/bin/env bash
# Glacier CLI Automated Installer for Linux and macOS
set -euo pipefail

VERSION="${GLACIER_VERSION:-latest}"
EXPECTED_SHA256="${GLACIER_SHA256:-}"
INSTALL_DIR="${HOME}/.glacier/bin"
EXE_TARGET="${INSTALL_DIR}/glacier"

UNAME_S="$(uname -s)"
UNAME_M="$(uname -m)"

case "${UNAME_S}" in
    Linux*)  OS_ID="linux" ;;
    Darwin*) OS_ID="osx" ;;
    *)
        echo "Unsupported OS '${UNAME_S}'. Falling back to dotnet tool install..."
        dotnet tool update -g Glacier.Cli || dotnet tool install -g Glacier.Cli
        exit 0
        ;;
esac

case "${UNAME_M}" in
    x86_64|amd64)  ARCH_ID="x64" ;;
    aarch64|arm64) ARCH_ID="arm64" ;;
    *)
        echo "Unsupported architecture '${UNAME_M}'. Falling back to dotnet tool install..."
        dotnet tool update -g Glacier.Cli || dotnet tool install -g Glacier.Cli
        exit 0
        ;;
esac

ASSET_NAME="glacier-${OS_ID}-${ARCH_ID}.tar.gz"
if [ "${VERSION}" = "latest" ]; then
    BASE_URL="https://github.com/ian-cowley/Glacier.Cli/releases/latest/download"
else
    if [[ ! "${VERSION}" =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "Error: invalid version '${VERSION}'." >&2
        exit 1
    fi
    TAG="${VERSION}"
    [[ "${TAG}" == v* ]] || TAG="v${TAG}"
    BASE_URL="https://github.com/ian-cowley/Glacier.Cli/releases/download/${TAG}"
fi

DOWNLOAD_URL="${BASE_URL}/${ASSET_NAME}"
CHECKSUMS_URL="${BASE_URL}/SHA256SUMS.txt"

echo "======================================================================"
echo "  GLACIER CLI: Pure C# .NET 10 AI Platform (${OS_ID}-${ARCH_ID})"
echo "======================================================================"

mkdir -p "${INSTALL_DIR}"

TMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/glacier.XXXXXX")
trap 'rm -rf "${TMP_DIR}"' EXIT
TMP_TAR="${TMP_DIR}/${ASSET_NAME}"
TMP_SUMS="${TMP_DIR}/SHA256SUMS.txt"

echo ""
echo "[1/3] Downloading Glacier CLI (${VERSION})..."
if ! curl --proto '=https' --tlsv1.2 -fsSL "${DOWNLOAD_URL}" -o "${TMP_TAR}"; then
    echo "Release archive download failed for ${OS_ID}-${ARCH_ID}." >&2
    exit 1
fi

if [ -z "${EXPECTED_SHA256}" ]; then
    if ! curl --proto '=https' --tlsv1.2 -fsSL "${CHECKSUMS_URL}" -o "${TMP_SUMS}"; then
        echo "Error: failed to download SHA256SUMS.txt for verification." >&2
        exit 1
    fi
    EXPECTED_SHA256=$(awk -v asset="${ASSET_NAME}" '$2 == asset || $2 == "*"asset { print $1; exit }' "${TMP_SUMS}")
    if [ -z "${EXPECTED_SHA256}" ]; then
        echo "Error: SHA256SUMS.txt does not contain an entry for ${ASSET_NAME}." >&2
        exit 1
    fi
fi

if command -v sha256sum >/dev/null 2>&1; then
    ACTUAL_SHA256=$(sha256sum "${TMP_TAR}" | awk '{print $1}')
elif command -v shasum >/dev/null 2>&1; then
    ACTUAL_SHA256=$(shasum -a 256 "${TMP_TAR}" | awk '{print $1}')
else
    echo "Error: sha256sum or shasum is required to verify download integrity." >&2
    exit 1
fi

if [ "${ACTUAL_SHA256,,}" != "${EXPECTED_SHA256,,}" ]; then
    echo "Error: SHA-256 verification failed for ${ASSET_NAME} (expected ${EXPECTED_SHA256}, actual ${ACTUAL_SHA256})." >&2
    exit 1
fi
echo "  ✓ SHA-256 verified (${ACTUAL_SHA256})."

# Reject path traversal, absolute paths, and symlink/hardlink entries before extraction.
while IFS= read -r entry; do
    case "${entry}" in
        /*|*../*|../*|*/..)
            echo "Error: unsafe path in archive: ${entry}" >&2
            exit 1
            ;;
    esac
done < <(tar -tzf "${TMP_TAR}")

if tar -tvzf "${TMP_TAR}" | grep -qE '^[lh]'; then
    echo "Error: refusing to extract archive containing symlinks or hardlinks." >&2
    exit 1
fi

tar -xzf "${TMP_TAR}" -C "${INSTALL_DIR}" --no-same-owner
chmod +x "${EXE_TARGET}"

echo "[2/3] Configuring PATH in shell profiles..."
SHELL_CONFIG=""
if [ -n "${ZSH_VERSION:-}" ] || [ -f "$HOME/.zshrc" ]; then
    SHELL_CONFIG="$HOME/.zshrc"
elif [ -n "${BASH_VERSION:-}" ] || [ -f "$HOME/.bashrc" ]; then
    SHELL_CONFIG="$HOME/.bashrc"
fi

if [ -n "$SHELL_CONFIG" ]; then
    if ! grep -q 'glacier/bin' "$SHELL_CONFIG"; then
        echo 'export PATH="$HOME/.glacier/bin:$PATH"' >> "$SHELL_CONFIG"
        echo "  ✓ Added ~/.glacier/bin to $SHELL_CONFIG"
    fi
fi

echo "[3/3] Verifying installation..."
export PATH="$HOME/.glacier/bin:$PATH"
"${EXE_TARGET}" --help > /dev/null

echo "======================================================================"
echo "  SUCCESS: Glacier CLI is installed to ${EXE_TARGET}"
echo "======================================================================"
echo "Quickstart: restart your terminal, then run:"
echo "  glacier devices"
echo "  glacier run <model.gguf> 'Hello World'"
echo "  glacier serve <model.gguf> --port 11434"
