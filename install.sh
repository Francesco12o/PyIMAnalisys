#!/bin/sh

# PyIMAnalisys v0.2.1 - Santa's Tree

set -u

PROJECT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$PROJECT_DIR" || exit 1

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

info() { printf "${GREEN}[INFO]${NC} %s\n" "$1"; }
warn() { printf "${YELLOW}[OPTIONAL]${NC} %s\n" "$1"; }
error() { printf "${RED}[ERROR]${NC} %s\n" "$1"; }
log() { printf "[LOGS] %s\n" "$1"; }

ask() {
while true; do
printf "%s [y/n]: " "$1"
read -r answer
case "$answer" in
y|Y|yes|YES|Yes) return 0 ;;
n|N|no|NO|No) return 1 ;;
*) echo "Please answer y or n." ;;
esac
done
}

run_privileged() {
if [ "$(id -u)" -eq 0 ]; then
"$@"
elif command -v sudo >/dev/null 2>&1; then
sudo "$@"
else
error "Root or sudo privileges required."
return 1
fi
}

echo "#############################"
echo "     Dependencies Installer"
echo "#############################"

if ask "Do you want to install dependencies?"; then

echo "Installing Python..."

if ! command -v python3 >/dev/null 2>&1; then
error "Python 3 is missing."
exit 1
fi

if ! python3 -m pip --version >/dev/null 2>&1; then
error "pip is missing."
exit 1
fi

echo
echo "Package Manager? [apk/apt/pacman/redhat]"
printf "Package Manager: "
read -r PACKAGE_MANAGER

case "$PACKAGE_MANAGER" in
apt)
PM=apt
;;
pacman)
PM=pacman
;;
apk)
PM=apk
;;
redhat)
if command -v dnf >/dev/null 2>&1; then
PM=dnf
elif command -v yum >/dev/null 2>&1; then
PM=yum
else
error "Neither dnf nor yum found."
exit 1
fi
;;

*)
error "Unsupported package manager."
exit 1
;;
esac

install_packages() {
case "$PM" in
apt)
run_privileged apt-get update &&
run_privileged apt-get install -y "$@"
;;
pacman)
run_privileged pacman -Sy --needed --noconfirm "$@"
;;
apk)
run_privileged apk add "$@"
;;
dnf)
run_privileged dnf install -y "$@"
;;
yum)
run_privileged yum install -y "$@"
;;
esac
}

log "[1] Executing requirements.txt..."

if [ ! -f requirements.txt ]; then
error "requirements.txt not found."
exit 1
fi

if python3 -m pip install --help 2>/dev/null |
grep -q -- '--break-system-packages'; then
python3 -m pip install --break-system-packages -r requirements.txt || exit 1
else
python3 -m pip install -r requirements.txt || exit 1
fi

info "Required dependencies installed."

echo

if ask "[2] Install optional requirements?"; then
echo "Requirements:"
echo "  PyTorch"

if [ ! -f optional.txt ]; then
error "optional.txt not found."
exit 1
fi

log "[2] Using optional.txt..."

if python3 -m pip install --help 2>/dev/null |
grep -q -- '--break-system-packages'; then
python3 -m pip install --break-system-packages -r optional.txt || exit 1
else
python3 -m pip install -r optional.txt || exit 1
fi

info "Optional requirements installed."

fi

else
info "Skipping Python dependencies."
fi

# ==========================================
# Optional system dependencies
# ==========================================

echo
echo "Any other things you may optionally want:"
echo "  Tesseract OCR"
echo "  Ollama"

if ask "Install Tesseract OCR?"; then

case "${PM:-}" in
apt) TESSERACT=tesseract-ocr ;;
pacman) TESSERACT=tesseract ;;
apk) TESSERACT=tesseract-ocr ;;
dnf|yum) TESSERACT=tesseract ;;

*)
error "Select a package manager by installing dependencies first."
TESSERACT=""
;;
esac

if [ -n "$TESSERACT" ]; then
install_packages "$TESSERACT" || exit 1
fi

fi

if ask "Install Ollama?"; then

if ! command -v curl >/dev/null 2>&1; then
warn "curl is required."
install_packages curl || exit 1
fi

if ask "Continue with the official Ollama installer?"; then
curl -fsSL https://ollama.com/install.sh | sh
fi

fi

# ==========================================
# Image generation
# ==========================================

echo
echo "#############################"
echo "     Image Generation Tools"
echo "#############################"

if ask "Enable image generation? pthimgen.py needs a compatible model."; then

mkdir -p imgen || exit 1

echo
echo "=========================================="
echo " LIGHTWEIGHT MODELS (1 GiB maximum)"
echo "=========================================="
echo "[1] Segmind Tiny-SD"
echo "[2] BK-SDM Tiny"
echo "[3] BK-SDM Tiny 2M"
echo "[4] BK-SDM v2 Tiny"
echo "[5] Stable Diffusion Turbo"

echo
echo "=========================================="
echo " HEAVY MODELS (no size limit)"
echo "=========================================="
echo "[6] BK-SDM Base"
echo "[7] BK-SDM Small"
echo "[8] BK-SDM Base 2M"
echo "[9] BK-SDM Small 2M"
echo "[10] BK-SDM v2 Base"
echo "[11] BK-SDM v2 Small"
echo "[12] Stable Diffusion 1.4"
echo "[13] Stable Diffusion 1.5"
echo "[14] Stable Diffusion 2.0"
echo "[15] Stable Diffusion 2.0 Base"
echo "[16] Stable Diffusion 2.1"
echo "[17] Stable Diffusion 2.1 Base"
echo "[18] Stable Diffusion XL Base 1.0"
echo "[19] Stable Diffusion XL Turbo"
echo "[20] Segmind SSD-1B"
echo "[21] Segmind Vega"
echo "[22] DreamShaper 8"
echo "[23] OpenJourney v4"
echo "[24] Analog Diffusion"
echo "[25] Comic Diffusion"
echo "[26] Realistic Vision V6"

echo
echo "=========================================="
echo " LEGACY BUDGETPIX CHECKPOINTS"
echo "=========================================="
echo "[27] BudgetPix JiT-B/16 256px (535 MB)"
echo "[28] BudgetPix JiT-B/32 512px (543 MB)"
echo "[29] BudgetPix MiniT2I 512px (1.04 GB)"

echo
echo "[0] Abort"
echo


echo "[30] Specify your own download link"
printf "Select model [0-30]: "
read -r MODEL

MODEL_NAME=""
MODEL_ID=""
MODEL_TYPE="diffusers"
MODEL_FILE=""
MODEL_URL=""
MAX_BYTES=0
MODEL_CATEGORY=""

case "$MODEL" in

0)
info "Download aborted."
;;

1)
MODEL_NAME="Segmind Tiny-SD"
MODEL_ID="segmind/tiny-sd"
MODEL_CATEGORY="light"
MAX_BYTES=1073741824
;;

2)
MODEL_NAME="BK-SDM Tiny"
MODEL_ID="nota-ai/bk-sdm-tiny"
MODEL_CATEGORY="light"
MAX_BYTES=1073741824
;;

3)
MODEL_NAME="BK-SDM Tiny 2M"
MODEL_ID="nota-ai/bk-sdm-tiny-2m"
MODEL_CATEGORY="light"
MAX_BYTES=1073741824
;;

4)
MODEL_NAME="BK-SDM v2 Tiny"
MODEL_ID="nota-ai/bk-sdm-v2-tiny"
MODEL_CATEGORY="light"
MAX_BYTES=1073741824
;;

5)
MODEL_NAME="Stable Diffusion Turbo"
MODEL_ID="stabilityai/sd-turbo"
MODEL_CATEGORY="light"
MAX_BYTES=1073741824
;;

6)
MODEL_NAME="BK-SDM Base"
MODEL_ID="nota-ai/bk-sdm-base"
MODEL_CATEGORY="heavy"
;;

7)
MODEL_NAME="BK-SDM Small"
MODEL_ID="nota-ai/bk-sdm-small"
MODEL_CATEGORY="heavy"
;;

8)
MODEL_NAME="BK-SDM Base 2M"
MODEL_ID="nota-ai/bk-sdm-base-2m"
MODEL_CATEGORY="heavy"
;;

9)
MODEL_NAME="BK-SDM Small 2M"
MODEL_ID="nota-ai/bk-sdm-small-2m"
MODEL_CATEGORY="heavy"
;;

10)
MODEL_NAME="BK-SDM v2 Base"
MODEL_ID="nota-ai/bk-sdm-v2-base"
MODEL_CATEGORY="heavy"
;;

11)
MODEL_NAME="BK-SDM v2 Small"
MODEL_ID="nota-ai/bk-sdm-v2-small"
MODEL_CATEGORY="heavy"
;;

12)
MODEL_NAME="Stable Diffusion 1.4"
MODEL_ID="CompVis/stable-diffusion-v1-4"
MODEL_CATEGORY="heavy"
;;

13)
MODEL_NAME="Stable Diffusion 1.5"
MODEL_ID="stable-diffusion-v1-5/stable-diffusion-v1-5"
MODEL_CATEGORY="heavy"
;;

14)
MODEL_NAME="Stable Diffusion 2.0"
MODEL_ID="stabilityai/stable-diffusion-2"
MODEL_CATEGORY="heavy"
;;

15)
MODEL_NAME="Stable Diffusion 2.0 Base"
MODEL_ID="stabilityai/stable-diffusion-2-base"
MODEL_CATEGORY="heavy"
;;

16)
MODEL_NAME="Stable Diffusion 2.1"
MODEL_ID="stabilityai/stable-diffusion-2-1"
MODEL_CATEGORY="heavy"
;;

17)
MODEL_NAME="Stable Diffusion 2.1 Base"
MODEL_ID="stabilityai/stable-diffusion-2-1-base"
MODEL_CATEGORY="heavy"
;;

18)
MODEL_NAME="Stable Diffusion XL Base 1.0"
MODEL_ID="stabilityai/stable-diffusion-xl-base-1.0"
MODEL_CATEGORY="heavy"
;;

19)
MODEL_NAME="Stable Diffusion XL Turbo"
MODEL_ID="stabilityai/sdxl-turbo"
MODEL_CATEGORY="heavy"
;;

20)
MODEL_NAME="Segmind SSD-1B"
MODEL_ID="segmind/SSD-1B"
MODEL_CATEGORY="heavy"
;;

21)
MODEL_NAME="Segmind Vega"
MODEL_ID="segmind/Segmind-Vega"
MODEL_CATEGORY="heavy"
;;

22)
MODEL_NAME="DreamShaper 8"
MODEL_ID="Lykon/dreamshaper-8"
MODEL_CATEGORY="heavy"
;;

23)
MODEL_NAME="OpenJourney v4"
MODEL_ID="prompthero/openjourney-v4"
MODEL_CATEGORY="heavy"
;;

24)
MODEL_NAME="Analog Diffusion"
MODEL_ID="wavymulder/Analog-Diffusion"
MODEL_CATEGORY="heavy"
;;

25)
MODEL_NAME="Comic Diffusion"
MODEL_ID="nitrosocke/Comic-Diffusion"
MODEL_CATEGORY="heavy"
;;

26)
MODEL_NAME="Realistic Vision V6"
MODEL_ID="SG161222/Realistic_Vision_V6.0_B1_noVAE"
MODEL_CATEGORY="heavy"
;;

27)
MODEL_NAME="BudgetPix JiT-B/16 256px"
MODEL_FILE="budgetpix_jit_b16_256.pth"
MODEL_TYPE="class-conditional"
MODEL_URL="https://huggingface.co/public-release-bp/BudgetPix/resolve/main/budgetpix_jit_b16_256.pth"
;;

28)
MODEL_NAME="BudgetPix JiT-B/32 512px"
MODEL_FILE="budgetpix_jit_b32_512.pth"
MODEL_TYPE="class-conditional"
MODEL_URL="https://huggingface.co/public-release-bp/BudgetPix/resolve/main/budgetpix_jit_b32_512.pth"
;;

29)
MODEL_NAME="BudgetPix MiniT2I 512px"
MODEL_FILE="budgetpix_minit2i_b_512.pt"
MODEL_TYPE="text-to-image"
MODEL_URL="https://huggingface.co/public-release-bp/BudgetPix/resolve/main/budgetpix_minit2i_b_512.pt"
;;

30)
MODEL_NAME="Custom Download"
MODEL_TYPE="custom-url"
;;

*)
error "Invalid selection."
exit 1
;;
esac

if [ "$MODEL" != "0" ]; then

info "Selected model: $MODEL_NAME"

if [ "$MODEL_TYPE" = "custom-url" ]; then
    printf "\nEnter direct download URL: "
    read -r MODEL_URL

    if [ -z "$MODEL_URL" ]; then
        error "No download URL provided."
        exit 1
    fi

    if ! command -v wget >/dev/null 2>&1; then
        error "wget is required for custom downloads."
        exit 1
    fi

    wget -c "$MODEL_URL" -P imgen/ || {
        error "Custom download failed."
        exit 1
    }

    info "Custom download completed."
    ls -lh imgen/

elif [ "$MODEL_TYPE" = "class-conditional" ] ||
   [ "$MODEL_TYPE" = "text-to-image" ]; then

TARGET="imgen/$MODEL_FILE"

if [ -f "$TARGET" ]; then
if ! ask "Model already exists. Download again?"; then
info "Keeping existing model."
exit 0
fi
fi

if ask "Download selected model?"; then

if command -v wget >/dev/null 2>&1; then
wget -c "$MODEL_URL" -O "$TARGET"
elif command -v curl >/dev/null 2>&1; then
curl -L --fail --retry 3 "$MODEL_URL" -o "$TARGET"
else
error "Install wget or curl first."
exit 1
fi

if [ ! -s "$TARGET" ]; then
error "Model download failed."
rm -f "$TARGET"
exit 1
fi

printf "%s\n" "$MODEL_TYPE" > imgen/model-type.txt
printf "%s\n" "$MODEL_FILE" > imgen/model-name.txt

info "Model downloaded successfully."
ls -lh "$TARGET"

fi

elif [ "$MODEL_TYPE" = "diffusers" ]; then

MODEL_DIR="imgen/$(printf '%s' "$MODEL_ID" | tr '/' '_')"

if [ -d "$MODEL_DIR" ]; then
if ! ask "Model directory already exists. Download again?"; then
info "Keeping existing model."
printf "%s\n" "$MODEL_DIR" > imgen/model-source.txt
printf "%s\n" "$MODEL_NAME" > imgen/model-name.txt
printf "%s\n" "diffusers" > imgen/model-type.txt
exit 0
fi
fi

if ask "Download selected model?"; then

echo
info "Checking Hugging Face repository and model size..."

if ! python3 -c "import huggingface_hub" >/dev/null 2>&1; then
    if ask "Download Hugging Face Hub?"; then
        python3 -m pip install --break-system-packages huggingface_hub || {
            error "Could not install huggingface_hub."
            exit 1
        }
    else
        error "Hugging Face Hub is required for this model."
        exit 1
    fi
fi

python3 - "$MODEL_ID" "$MODEL_NAME" "$MODEL_DIR" "$MAX_BYTES" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

repo_id = sys.argv[1]
model_name = sys.argv[2]
model_dir = Path(sys.argv[3])
max_bytes = int(sys.argv[4])

try:
    api = HfApi()
    model_info = api.model_info(repo_id, files_metadata=True)

    files = model_info.siblings

    if not files:
        raise RuntimeError("The repository contains no files.")

    sizes = [getattr(file, "size", None) for file in files]

    if any(size is None for size in sizes):
        raise RuntimeError(
            "Could not verify the size of every repository file."
        )

    total_size = sum(sizes)

    print(f"Repository: {repo_id}")
    print(f"Total repository size: {total_size / (1024 ** 3):.3f} GiB")

    if max_bytes > 0 and total_size > max_bytes:
        raise RuntimeError(
            "This model exceeds the 1 GiB Lightweight limit. "
            "Choose a suitable Heavy model instead."
        )

    model_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading repository...")

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(model_dir)
    )

    if not (model_dir / "model_index.json").is_file():
        raise RuntimeError(
            "Download finished, but model_index.json was not found. "
            "This repository may not be a complete Diffusers pipeline."
        )

    Path("imgen/model-type.txt").write_text(
        "diffusers\n", encoding="utf-8"
    )

    Path("imgen/model-name.txt").write_text(
        model_name + "\n", encoding="utf-8"
    )

    Path("imgen/model-source.txt").write_text(
        str(model_dir) + "\n", encoding="utf-8"
    )

    print("Model downloaded successfully.")
    print(f"Model directory: {model_dir}")

except Exception as exc:
    print(f"[ERROR] {exc}", file=sys.stderr)
    sys.exit(1)
PY

if [ "$?" -ne 0 ]; then
error "Model installation failed."
exit 1
fi

info "Diffusers model installation completed."
ls -lh "$MODEL_DIR"

fi

fi

fi

else
info "Image generation skipped."
fi

echo
echo "########################################"
echo " PyIMAnalisys v0.2.1 - Santa's Tree"
echo " Installation completed!"
echo "########################################"
