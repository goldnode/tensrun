#!/bin/sh
# Installs this machine's tensrun package with the distribution's own tool, then checks it: its files, its version,
# and a reply from a tiny model. Run as root in a distribution's container, from the repository root:
#
#   packaging/smoke-test.sh <folder with the packages> <tiny model file>
#
# POSIX sh, as some distributions' images have no bash.
set -eu

dist=$1
model=$2
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)

fail() {
    echo "FAILED: $*" >&2
    exit 1
}

case $(uname -m) in
    x86_64) deb_arch=amd64 rpm_arch=x86_64 ;;
    aarch64) deb_arch=arm64 rpm_arch=aarch64 ;;
    *) fail "unknown machine $(uname -m)" ;;
esac

# The paths start with ./ so that apt and dnf install the file instead of searching their repositories. Installing
# also installs the declared dependencies, which checks that each distribution has them under those names.
if command -v apt-get > /dev/null 2>&1; then
    pkg=./$dist/tensrun_${version}-1_${deb_arch}.deb
    [ -f "$pkg" ] || fail "$pkg is missing"
    [ "$(dpkg-deb -f "$pkg" Architecture)" = "$deb_arch" ] || fail "wrong architecture in $pkg"
    listing=$(dpkg -c "$pkg")
    licences="usr/share/doc/tensrun/copyright usr/share/doc/tensrun/THIRD-PARTY-LICENSES.txt"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y "$pkg"
else
    pkg=./$dist/tensrun-${version}-1.${rpm_arch}.rpm
    [ -f "$pkg" ] || fail "$pkg is missing"
    [ "$(rpm -qp --qf '%{ARCH}' "$pkg" 2> /dev/null)" = "$rpm_arch" ] || fail "wrong architecture in $pkg"
    listing=$(rpm -qlp "$pkg" 2> /dev/null)
    licences="usr/share/licenses/tensrun/LICENSE-MIT usr/share/licenses/tensrun/LICENSE-APACHE"
    licences="$licences usr/share/licenses/tensrun/THIRD-PARTY-LICENSES.txt"
    if command -v dnf > /dev/null 2>&1; then
        dnf install -y "$pkg"
    elif command -v zypper > /dev/null 2>&1; then
        # zypper exits 106 when it installed the package but skipped a repository it could not refresh (a mirror
        # caught mid-sync: tensrun 0.4.0's release, openSUSE Tumbleweed); the package's install is what is checked.
        status=0
        zypper --non-interactive install --allow-unsigned-rpm "$pkg" || status=$?
        case $status in
            0) ;;
            106) rpm -q tensrun > /dev/null || fail "zypper skipped a repository and tensrun is not installed" ;;
            *) fail "zypper exited $status" ;;
        esac
    else
        fail "no apt-get, dnf or zypper here"
    fi
fi

# The package's own list of files, not the disk: some images are set up to leave documentation out when installing.
for file in usr/bin/tensrun usr/share/man/man1/tensrun.1.gz usr/share/doc/tensrun/README.md $licences; do
    case $listing in
        *"$file"*) ;;
        *) fail "$pkg does not hold $file" ;;
    esac
done

expected="tensrun $version"
actual=$(tensrun --version | head -n 1)
[ "$actual" = "$expected" ] || fail "tensrun --version said '$actual', expected '$expected'"

# Real work, not only a version: a reply from the tiny model, on the CPU (the containers have no GPU).
tensrun run -m "$model" --device cpu --max-tokens 5 "Hello" > /tmp/reply.txt || fail "tensrun run failed"
echo "replied with $(wc -c < /tmp/reply.txt) bytes"

echo "OK: $pkg"
