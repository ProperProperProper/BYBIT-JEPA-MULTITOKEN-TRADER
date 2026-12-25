#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

VERSION="0.1.1"
ARCH="x86_64"
OS="linux"
PKG_NAME="bybit-btc-trader-${VERSION}-${ARCH}-${OS}"
DIST_DIR="${ROOT}/dist"
STAGE_DIR="$(mktemp -d)"

cleanup() {
    rm -rf "${STAGE_DIR}"
}
trap cleanup EXIT

echo "==> Building BYBIT-JEPA-MULTITOKEN-TRADER (bybit-btc-trader release)..."
cargo build --manifest-path "${ROOT}/app/Cargo.toml" --release --bin bybit-btc-trader

BIN_PATH="${ROOT}/app/target/release/bybit-btc-trader"
if [[ ! -x "${BIN_PATH}" ]]; then
    echo "ERROR: Expected release binary not found at ${BIN_PATH}" >&2
    exit 1
fi

echo "==> Staging ${PKG_NAME}..."
PKG_ROOT="${STAGE_DIR}/${PKG_NAME}"
mkdir -p \
    "${PKG_ROOT}/bin" \
    "${PKG_ROOT}/share/applications" \
    "${PKG_ROOT}/lib/systemd/user"

install -m 0755 "${BIN_PATH}" "${PKG_ROOT}/bin/bybit-btc-trader"
install -m 0644 "${ROOT}/packaging/bybit-btc-trader.desktop" "${PKG_ROOT}/share/applications/bybit-btc-trader.desktop"
install -m 0644 "${ROOT}/packaging/bybit-btc-trader.service" "${PKG_ROOT}/lib/systemd/user/bybit-btc-trader.service"
install -m 0644 "${ROOT}/README.md" "${PKG_ROOT}/README.md"

cat > "${PKG_ROOT}/install.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

PREFIX="${PREFIX:-/usr}"
PKG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

install -Dm0755 "${PKG_DIR}/bin/bybit-btc-trader" "${PREFIX}/bin/bybit-btc-trader"
install -Dm0644 "${PKG_DIR}/share/applications/bybit-btc-trader.desktop" "${PREFIX}/share/applications/bybit-btc-trader.desktop"
install -Dm0644 "${PKG_DIR}/lib/systemd/user/bybit-btc-trader.service" "${PREFIX}/lib/systemd/user/bybit-btc-trader.service"

echo "Installed bybit-btc-trader to ${PREFIX}"
echo "To enable the user service: systemctl --user daemon-reload && systemctl --user enable --now bybit-btc-trader.service"
EOF
chmod 0755 "${PKG_ROOT}/install.sh"

mkdir -p "${DIST_DIR}"
TARBALL="${DIST_DIR}/${PKG_NAME}.tar.gz"
SHAFILE="${TARBALL}.sha256"

echo "==> Creating ${TARBALL}..."
tar -C "${STAGE_DIR}" -czf "${TARBALL}" "${PKG_NAME}"

echo "==> Generating SHA-256 checksum..."
(
    cd "${DIST_DIR}"
    sha256sum "${PKG_NAME}.tar.gz" > "${PKG_NAME}.tar.gz.sha256"
)

echo "==> Done:"
echo "  ${TARBALL}"
echo "  ${SHAFILE}"
