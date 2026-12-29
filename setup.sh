#!/usr/bin/env bash
# U1 Scan Studio setup (Linux): a private Python 3.10 environment in .venv (uv, no system Python needed), the
# packages, optionally the model-building packages (NVIDIA graphics card, or AMD Radeon with ROCm), and an application-menu entry.
#   ./setup.sh [--gpu auto|yes|no] [--no-shortcut]
# Run again any time: it only adds what is missing. Needs x86_64 and glibc 2.35+ (Ubuntu 22.04, Debian 12, Fedora 36).
set -euo pipefail
APP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP"
GPU=auto; SHORTCUT=1
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) GPU="${2:-}"; shift 2 ;;
    --gpu=*) GPU="${1#*=}"; shift ;;
    --no-shortcut) SHORTCUT=0; shift ;;
    -h|--help) sed -n 2,5p "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1 (see --help)"; exit 2 ;;
  esac
done
case "$GPU" in auto|yes|no) ;; *) echo "--gpu takes auto, yes or no"; exit 2 ;; esac
mkdir -p .tools
exec > >(tee -a .tools/setup.log) 2>&1
trap 'echo; echo "Setup failed. Log: $APP/.tools/setup.log"' ERR
step() { printf '\n== %s\n' "$1"; }

[ "$(uname -m)" = x86_64 ] || { echo "U1 Scan Studio needs an x86_64 PC (this is $(uname -m))."; exit 1; }

# 1. uv (a small Python installer, kept inside the app folder)
UV="$APP/.tools/uv/uv"
if [ ! -x "$UV" ]; then
  step "Downloading uv"
  mkdir -p .tools/uv
  url="https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-unknown-linux-gnu.tar.gz"
  if command -v curl >/dev/null 2>&1; then curl -fsSL "$url"; else wget -qO- "$url"; fi | tar -xz -C .tools/uv --strip-components=1
fi
export UV_PYTHON_INSTALL_DIR="$APP/.tools/python" UV_CACHE_DIR="$APP/.tools/cache"

# 2. Python 3.10 + packages
PY="$APP/.venv/bin/python"
if [ ! -x "$PY" ]; then step "Python 3.10"; "$UV" venv .venv --python 3.10 --managed-python; fi
step "Packages"
"$UV" pip install --python "$PY" -r requirements.txt -r requirements-cloud.txt

# 3. the window (Qt WebEngine) needs a few system libraries: name the missing ones
step "Checking system libraries"
QT="$("$PY" -c 'import os, PyQt6; print(os.path.join(os.path.dirname(PyQt6.__file__), "Qt6"))')"
missing="$( { ldd "$QT/plugins/platforms/libqxcb.so" "$QT/lib/libQt6WebEngineCore.so.6" 2>/dev/null || true; } | awk '/not found/ {print $1}' | sort -u | tr '\n' ' ')"
if [ -n "$missing" ]; then
  echo "Missing system libraries for the app window: $missing"
  echo "Ubuntu / Debian:  sudo apt install libnss3 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libegl1 libasound2 libxcomposite1 libxdamage1 libxrandr2 libxtst6"
  FPK="nss libxkbcommon-x11 xcb-util-cursor xcb-util-wm xcb-util-keysyms libglvnd-egl alsa-lib libXcomposite libXdamage libXrandr libXtst"
  if [ -e /run/ostree-booted ]; then   # Fedora Atomic (Silverblue, Kinoite): no dnf on the host
    echo "Fedora Silverblue / Kinoite:  sudo rpm-ostree install $FPK   (then restart the PC)"
  else
    echo "Fedora:           sudo dnf install $FPK"
  fi
  echo "Then start U1 Scan Studio (no need to run setup again)."
else
  echo "ok"
fi

# 4. model building: an NVIDIA graphics card (CUDA), or an AMD Radeon card (ROCm, 2026-12-23: GitHub issue #5)
has_nvidia=0; command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && has_nvidia=1
# AMD: a Radeon on the PCI bus (vendor 0x1002) and the ROCm compute device /dev/kfd (amdgpu kernel driver, in the stock
# kernel); the PyTorch ROCm packages bring their own ROCm libraries, no system ROCm install is needed
has_amd=0
if [ -e /dev/kfd ] && grep -qs 0x1002 /sys/class/drm/card*/device/vendor; then has_amd=1; fi
if [ "$GPU" = auto ]; then GPU=$([ $has_nvidia = 1 ] || [ $has_amd = 1 ] && echo yes || echo no); fi
if [ "$GPU" = yes ] && [ $has_nvidia = 0 ] && [ $has_amd = 0 ]; then
  echo "No NVIDIA driver (nvidia-smi) or AMD ROCm device (/dev/kfd) found: skipping model building. Scans can be exported and built on another PC."; GPU=no
fi
if [ "$GPU" = yes ]; then
  if [ $has_nvidia = 1 ]; then
    # 2026-12-27 (GitHub issue #8, RTX 5090): the CUDA 12.6 build of PyTorch has kernels up to compute capability 9.0;
    # RTX 50 series cards (12.0) and other Blackwell cards (10.x) need the CUDA 13.0 build (driver 580 or newer), which
    # no longer runs on the oldest cards (GTX 900/1000), so each PC gets the build its card needs
    nv=$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null || true)
    [ -n "${U1_SETUP_FAKE_NVIDIA:-}" ] && nv=$U1_SETUP_FAKE_NVIDIA   # tests: "NVIDIA GeForce RTX 5090, 12.0, 576.02"
    new=$(printf '%s\n' "$nv" | awk -F', *' 'NF >= 3 && $2 + 0 >= 10' | head -n 1)
    req=requirements-gpu.txt; cuda=CUDA
    if [ -n "$new" ]; then
      req="$APP/.tools/requirements-gpu-cu130.txt"; cuda="CUDA 13.0"; mkdir -p "$APP/.tools"
      sed 's/cu126/cu130/g' requirements-gpu.txt > "$req"
      drv=$(printf '%s' "$new" | awk -F', *' '{print $3}'); name=$(printf '%s' "$new" | awk -F', *' '{print $1}')
      if [ "${drv%%.*}" -lt 580 ] 2>/dev/null; then
        echo "$name needs NVIDIA driver 580 or newer (this PC has $drv): update the graphics driver, then run ./setup.sh --gpu yes again."
      fi
    fi
    step "Model building (PyTorch with $cuda, about 3 GB)"
    "$UV" pip install --python "$PY" --index-strategy unsafe-best-match -r "$req"
  else
    step "Model building (PyTorch with ROCm for the AMD card, about 4 GB)"
    "$UV" pip install --python "$PY" --index-strategy unsafe-best-match -r requirements-gpu-rocm.txt
  fi
  # a small calculation on the card: "GPU: True" alone does not mean this PyTorch has kernels for it
  "$PY" -c "import torch; ok = torch.cuda.is_available(); print('GPU:', ok, torch.cuda.get_device_name(0) if ok else ''); ok and print('GPU test:', int((torch.ones(4, device='cuda') * 2).sum()) == 8)" || true
  if [ $has_nvidia = 0 ] && ! [ -r /dev/kfd -a -w /dev/kfd ]; then
    echo "The AMD card is not usable by your user: add it to the render and video groups (sudo usermod -aG render,video \$USER), log out and in again."
  fi
else
  echo "Model building not installed: this PC scans; export scans to build them on a PC with an NVIDIA card (or an AMD card on Linux), or build in the cloud (Build on > Cloud)."
fi

# 5. application menu entry
chmod +x "$APP/u1-scan-studio" "$APP/setup.sh" 2>/dev/null || true
if [ $SHORTCUT = 1 ]; then
  step "Application menu"
  dir="${XDG_DATA_HOME:-$HOME/.local/share}/applications"; mkdir -p "$dir"
  cat > "$dir/u1-scan-studio.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=U1 Scan Studio
Comment=3D scanning with the Snapmaker U1 camera and a turntable
Exec="$APP/u1-scan-studio"
Icon=$APP/app/icon.png
Terminal=false
Categories=Graphics;3DGraphics;
EOF
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$dir" >/dev/null 2>&1 || true
  echo "added: $dir/u1-scan-studio.desktop"
fi
step "Done. Start U1 Scan Studio from the application menu, or run: $APP/u1-scan-studio"
