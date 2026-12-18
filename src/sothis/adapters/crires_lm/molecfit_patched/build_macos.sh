#!/bin/bash
# Build the SOTHIS-patched telluriccorr 4.3.3 for the native macOS (Homebrew) molecfit.
# Result: lib/libtelluriccorr.1.dylib next to this script. It's loaded only by the
# generator's MOLECFIT_BACKEND=native-patched (via DYLD_LIBRARY_PATH); Homebrew is untouched.
# Needs: Homebrew cpl@7.4, libcext, cfitsio, telluriccorr; Xcode command line tools.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
url="https://ftp.eso.org/pub/dfs/pipelines/libraries/telluriccorr/telluriccorr-4.3.3.tar.gz"
sha="dffc4ef40d7d279f11ab402fc711724b3fd52412331b0baffb6ccf100d3b39d3"
work="$(mktemp -d /tmp/sothis-telluriccorr.XXXXXX)"   # no spaces: libtool dislikes them
trap 'rm -rf "$work"' EXIT
cd "$work"
cached="$(ls "$HOME"/Library/Caches/Homebrew/downloads/*molecfit-kit-4.4.4-10.tar.gz 2>/dev/null | head -1 || true)"
if [ -n "$cached" ]; then
    tar -xzf "$cached" molecfit-kit-4.4.4-10/telluriccorr-4.3.3.tar.gz
    mv molecfit-kit-4.4.4-10/telluriccorr-4.3.3.tar.gz .
else
    curl -fsSLO "$url"
fi
echo "$sha  telluriccorr-4.3.3.tar.gz" | shasum -a 256 -c -
tar -xzf telluriccorr-4.3.3.tar.gz
cd telluriccorr-4.3.3
patch -p0 < "$here/telluriccorr-4.3.3-sothis.patch"
brew="$(brew --prefix)"
./configure --prefix="$work/install" --with-cpl="$brew/opt/cpl@7.4" CC=/usr/bin/clang \
    CPPFLAGS="-I$brew/opt/libcext/include -I$brew/opt/cfitsio/include" \
    LDFLAGS="-L$brew/opt/libcext/lib -L$brew/opt/cfitsio/lib" > "$work/configure.log"
make -j"$(sysctl -n hw.ncpu)" > "$work/make.log"
make install > "$work/install.log"
mkdir -p "$here/lib"
cp -f "$work"/install/lib/libtelluriccorr*.dylib "$here/lib/"
echo "Installed: $(ls "$here/lib")"
