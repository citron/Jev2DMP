#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Installation complète "from scratch" — DGX Spark (ARM64 / GB10, 128 Go)
#   1. Référentiels officiels ANS NOS (JDV_J57, JDV_J66, ASS_X16 -> 11 classes, 107 types XDS)
#   2. vLLM nightly cu132 + Cloudflare/clef-2 (BF16 disk_offload par défaut, ou NVFP4)
#      - Patch intégré bug vLLM #66392 (255 options sur JointSchemaStrategy)
#      - Exécution non-root, HF_HUB_OFFLINE=1, zéro télémétrie, isolation eBPF loopback
#   3. Binaire Go statique (CGO_ENABLED=0) : REST (/classify) + MCP Streamable HTTP (/mcp)
# ==============================================================================

# --- Paramètres surchargeables par variables d'environnement ------------------
CLEF2_MODE="${CLEF2_MODE:-bf16}"                  # "bf16" (défaut, ~114 Go) ou "nvfp4" (~47 Go)
MODEL_REVISION="${MODEL_REVISION:-}"              # Optionnel : SHA commit HF épinglé
VLLM_CHANNEL="${VLLM_CHANNEL:-nightly}"           # "nightly" (cu132) ou "stable"
VLLM_BIN="${VLLM_BIN:-}"                          # Optionnel : binaire vllm déjà installé
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT:-0}" # 1 = déterminisme bit-à-bit

LISTEN_ADDR="${LISTEN_ADDR:-127.0.0.1:8080}"
CLASSIFY_MODE="${CLASSIFY_MODE:-flat}"            # "flat" (1 passe, 107 codes) ou "hierarchical"
CONFIDENCE_THRESHOLD="${CONFIDENCE_THRESHOLD:-0.85}"
MARGIN_THRESHOLD="${MARGIN_THRESHOLD:-0.20}"
MAX_STATE_BYTES="${MAX_STATE_BYTES:-48000}"       # Troncature 65% tête + 35% fin (0 = désactivé)
AUTH_TOKEN="${AUTH_TOKEN:-}"                      # Optionnel : active Bearer auth sur /mcp et /classify

SERVICE_USER="${SERVICE_USER:-dmp-clef2}"
INSTALL_DIR="${INSTALL_DIR:-/opt/dmp-classifier}"
CONFIG_DIR="${CONFIG_DIR:-/etc/dmp-classifier}"
DATA_DIR="${DATA_DIR:-/var/lib/dmp-classifier}"
HF_HOME="${HF_HOME:-${DATA_DIR}/hf-cache}"
HF_TOKEN="${HF_TOKEN:-}"                          # Optionnel (téléchargement HF authentifié)
OFFLINE_NOS_DIR="${OFFLINE_NOS_DIR:-}"            # Optionnel : dossier local contenant les 3 JSON ANS
SKIP_DISK_CHECK="${SKIP_DISK_CHECK:-0}"

# URLs officielles ANS NOS (FHIR JSON)
URL_JDV_J57="https://mos.esante.gouv.fr/NOS/JDV_J57-ClassCode-DMP/FHIR/JDV-J57-ClassCode-DMP/JDV_J57-ClassCode-DMP-FHIR.json"
URL_JDV_J66="https://mos.esante.gouv.fr/NOS/JDV_J66-TypeCode-DMP/FHIR/JDV-J66-TypeCode-DMP/JDV_J66-TypeCode-DMP-FHIR.json"
URL_ASS_X16="https://mos.esante.gouv.fr/NOS/ASS_X16-CorrespondanceType-Classe-DMP/FHIR/ASS-X16-CorrespondanceType-Classe-DMP/ASS_X16-CorrespondanceType-Classe-DMP-FHIR.json"

BUILD_DIR=""
cleanup() {
  if [[ -n "${BUILD_DIR}" && -d "${BUILD_DIR}" ]]; then
    rm -rf "${BUILD_DIR}"
  fi
}
trap cleanup EXIT

log()  { printf '\033[1;34m[DMP-MCP]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[WARN]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[ERREUR]\033[0m %s\n' "$*" >&2; exit 1; }

ver_ge() {
  local lowest
  lowest="$(printf '%s\n%s\n' "$2" "$1" | sort -V | awk 'NR==1{print}')"
  [[ "${lowest}" == "$2" ]]
}

is_loopback_host() {
  [[ "$1" == "127.0.0.1" || "$1" == "::1" || "$1" == "localhost" ]]
}

# --- 1. Vérifications préalables (OS, GPU, disque, utilisateur) ---------------
[[ "${EUID}" -eq 0 ]] || die "Exécute ce script en root (ex: sudo -E ./$0)."

ARCH="$(uname -m)"
case "${ARCH}" in
  aarch64) GO_ARCH="arm64" ;;
  x86_64)  GO_ARCH="amd64"; warn "Architecture x86_64 détectée (script optimisé pour DGX Spark aarch64)." ;;
  *)       die "Architecture non supportée : ${ARCH}" ;;
esac

case "${CLEF2_MODE}" in
  bf16)
    MODEL_ID="${MODEL_ID:-Cloudflare/clef-2}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.72}"
    KV_CACHE_DTYPE=""
    REQUIRED_DISK_GB=135
    ;;
  nvfp4)
    MODEL_ID="${MODEL_ID:-IteraCompute/clef-2-NVFP4}"
    MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
    GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.65}"
    KV_CACHE_DTYPE="fp8"
    REQUIRED_DISK_GB=60
    ;;
  *)
    die "CLEF2_MODE invalide : '${CLEF2_MODE}' (attendu : 'bf16' ou 'nvfp4')."
    ;;
esac

command -v systemctl >/dev/null 2>&1 || die "systemd est requis."
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi introuvable."
command -v python3 >/dev/null 2>&1 || die "python3 est requis."

log "Hôte détecté (${ARCH}) :"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sed 's/^/  GPU : /'
free -h | awk '/^Mem:/ {printf "  RAM : %s total (%s disponible)\n", $2, $7}'
log "Mode Clef-2 : ${CLEF2_MODE} -> ${MODEL_ID} (max_len=${MAX_MODEL_LEN}, gpu_util=${GPU_MEM_UTIL})"

# Prérequis système minimaux
MISSING_PKGS=()
for cmd in curl tar ca-certificates; do
  if [[ "${cmd}" == "ca-certificates" ]]; then
    [[ -f /etc/ssl/certs/ca-certificates.crt ]] || MISSING_PKGS+=(ca-certificates)
  elif ! command -v "${cmd}" >/dev/null 2>&1; then
    MISSING_PKGS+=("${cmd}")
  fi
done
if (( ${#MISSING_PKGS[@]} > 0 )); then
  log "Installation des prérequis manquants : ${MISSING_PKGS[*]}"
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING_PKGS[@]}"
fi

mkdir -p "${INSTALL_DIR}" "${CONFIG_DIR}" "${DATA_DIR}/nos" "${DATA_DIR}/cache" "${DATA_DIR}/config" "${HF_HOME}"

if [[ "${SKIP_DISK_CHECK}" != "1" ]]; then
  AVAIL_GB="$(df -BG --output=avail "${HF_HOME}" | awk 'NR==2{gsub(/[^0-9]/,""); print $1}')"
  USED_HF_GB="$(du -sBG "${HF_HOME}" 2>/dev/null | awk '{gsub(/[^0-9]/,"",$1); print $1}')"
  EFFECTIVE_GB="$(( AVAIL_GB + USED_HF_GB ))"
  log "Espace disque sur ${HF_HOME} : ${AVAIL_GB} Go libres (+ ${USED_HF_GB} Go déjà en cache, requis : ${REQUIRED_DISK_GB} Go)"
  if (( EFFECTIVE_GB < REQUIRED_DISK_GB )); then
    die "Espace disque insuffisant pour ${MODEL_ID} (${EFFECTIVE_GB} Go < ${REQUIRED_DISK_GB} Go). Utilise CLEF2_MODE=nvfp4 ou change HF_HOME."
  fi
fi

# Utilisateur système dédié sans privilèges pour vLLM
if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
  log "Création de l'utilisateur système non-privilégié '${SERVICE_USER}'..."
  useradd --system --home-dir "${DATA_DIR}" --no-create-home --shell /usr/sbin/nologin "${SERVICE_USER}"
fi

SUPP_GROUPS=()
for grp in video render; do
  if getent group "${grp}" >/dev/null 2>&1; then
    usermod -aG "${grp}" "${SERVICE_USER}"
    SUPP_GROUPS+=("${grp}")
  fi
done
SUPP_GROUPS_LINE=""
if (( ${#SUPP_GROUPS[@]} > 0 )); then
  SUPP_GROUPS_LINE="SupplementaryGroups=${SUPP_GROUPS[*]}"
fi

# Réglage mémoire unifiée GB10 (préserve le page cache Linux pour la table Engram disk_offload)
log "Réglage vm.swappiness=10 pour la mémoire unifiée GB10..."
sysctl -w vm.swappiness=10 >/dev/null
printf 'vm.swappiness = 10\n' > /etc/sysctl.d/99-dgx-spark-clef2.conf

# --- 2. Téléchargement ANS NOS (JDV_J57, JDV_J66, ASS_X16) & matrice XDS -----
NOS_DIR="${DATA_DIR}/nos"
fetch_nos() {
  local name="$1" url="$2"
  if [[ -n "${OFFLINE_NOS_DIR}" && -f "${OFFLINE_NOS_DIR}/${name}" ]]; then
    log "Copie locale ANS NOS : ${name}"
    cp -f "${OFFLINE_NOS_DIR}/${name}" "${NOS_DIR}/${name}.tmp"
  else
    log "Téléchargement ANS NOS : ${name}"
    curl -fsSL --retry 3 --connect-timeout 15 --max-time 60 "${url}" -o "${NOS_DIR}/${name}.tmp"
  fi
  python3 -c '
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
rt = d.get("resourceType")
assert rt in ("ValueSet", "ConceptMap"), f"resourceType inattendu: {rt!r}"
' "${NOS_DIR}/${name}.tmp" || die "Le fichier téléchargé ${name} n'est pas un JSON FHIR valide."
  mv -f "${NOS_DIR}/${name}.tmp" "${NOS_DIR}/${name}"
}

fetch_nos "JDV_J57-ClassCode-DMP-FHIR.json" "${URL_JDV_J57}"
fetch_nos "JDV_J66-TypeCode-DMP-FHIR.json" "${URL_JDV_J66}"
fetch_nos "ASS_X16-CorrespondanceType-Classe-DMP-FHIR.json" "${URL_ASS_X16}"

cat <<'EOF' > "${INSTALL_DIR}/build_dmp_matrix.py"
#!/usr/bin/env python3
"""Génère dmp_matrix.json (alimentation XDS DMP) depuis JDV_J57, JDV_J66 et ASS_X16."""
import json
import os
import sys
from pathlib import Path

# Enveloppe technique IHE XDS-SD (signature électronique), jamais un document clinique
EXCLUDED_CLASS_CODES = {"urn:oid:1.3.6.1.4.1.19376.1.2.1.1.1"}


def system_to_xds_oid(system: str) -> str:
    s = (system or "").strip()
    if "loinc.org" in s:
        return "2.16.840.1.113883.6.1"
    if "TRE_A03-ClasseDocument" in s or "TRE-A03-ClasseDocument" in s:
        return "1.2.250.1.213.1.1.4.1"
    if "TRE_A05-TypeDocComplementaire" in s or "TRE-A05-TypeDocComplementaire" in s:
        return "1.2.250.1.213.1.1.4.12"
    if "TRE_A12-NomenclatureASTM" in s or "TRE-A12-NomenclatureASTM" in s:
        return "ASTM"
    return s


def parse_valueset(path: Path) -> tuple[str, dict[str, dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("version") or data.get("date") or "unknown"
    concepts: dict[str, dict] = {}

    for inc in data.get("compose", {}).get("include", []):
        system = inc.get("system", "")
        oid = system_to_xds_oid(system)
        for c in inc.get("concept", []):
            code = c.get("code")
            if not code:
                continue
            display = (c.get("display") or code).strip()
            designations = []
            seen = {display.lower()}
            for d in c.get("designation", []):
                val = (d.get("value") or "").strip()
                if val and val.lower() not in seen:
                    seen.add(val.lower())
                    designations.append(val)
            concepts[code] = {
                "label": display,
                "description": " ; ".join(designations[:2]) if designations else "",
                "system": system,
                "coding_scheme": oid,
            }

    if not concepts:
        for c in data.get("expansion", {}).get("contains", []):
            code = c.get("code")
            if code:
                display = (c.get("display") or code).strip()
                system = c.get("system", "")
                concepts[code] = {
                    "label": display,
                    "description": "",
                    "system": system,
                    "coding_scheme": system_to_xds_oid(system),
                }

    if not concepts:
        raise RuntimeError(f"Aucun concept trouvé dans {path}")
    return version, concepts


def parse_conceptmap(path: Path, class_codes: set[str], type_codes: set[str]) -> tuple[str, dict[str, list[str]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    version = data.get("version") or data.get("date") or "unknown"
    mapping: dict[str, list[str]] = {}

    for grp in data.get("group", []):
        for elem in grp.get("element", []):
            src = elem.get("code")
            for tgt in elem.get("target", []):
                dst = tgt.get("code")
                if not src or not dst:
                    continue
                if src in type_codes and dst in class_codes:
                    mapping.setdefault(dst, []).append(src)
                elif src in class_codes and dst in type_codes:
                    mapping.setdefault(src, []).append(dst)

    return version, mapping


def main() -> None:
    nos_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    v_j57, classes = parse_valueset(nos_dir / "JDV_J57-ClassCode-DMP-FHIR.json")
    v_j66, types = parse_valueset(nos_dir / "JDV_J66-TypeCode-DMP-FHIR.json")
    v_x16, class_to_types = parse_conceptmap(
        nos_dir / "ASS_X16-CorrespondanceType-Classe-DMP-FHIR.json",
        set(classes.keys()),
        set(types.keys()),
    )

    matrix_classes: dict[str, dict] = {}
    mapped_types: set[str] = set()
    excluded_types: set[str] = set()

    for ccode, cmeta in sorted(classes.items()):
        tlist = sorted(set(class_to_types.get(ccode, [])))
        if ccode in EXCLUDED_CLASS_CODES:
            excluded_types.update(tlist)
            continue

        tmap: dict[str, dict] = {}
        for tcode in tlist:
            tmeta = types[tcode]
            mapped_types.add(tcode)
            tmap[tcode] = {
                "label": tmeta["label"],
                "description": tmeta["description"],
                "system": tmeta["system"],
                "coding_scheme": tmeta["coding_scheme"],
            }

        all_labels = ", ".join(tmap[t]["label"] for t in tlist)
        base_desc = cmeta["description"] or cmeta["label"]
        desc = f"{base_desc} ({all_labels})" if all_labels else base_desc

        matrix_classes[ccode] = {
            "label": cmeta["label"],
            "description": desc,
            "system": cmeta["system"],
            "coding_scheme": cmeta["coding_scheme"],
            "type_codes": tmap,
        }

    if len(matrix_classes) < 10 or len(mapped_types) < 80:
        raise RuntimeError(f"Intégrité ANS invalide : {len(matrix_classes)} classes, {len(mapped_types)} types")

    payload = {
        "version": f"ANS-JDV_J57:{v_j57}|JDV_J66:{v_j66}|ASS_X16:{v_x16}",
        "sources": {"JDV_J57": v_j57, "JDV_J66": v_j66, "ASS_X16": v_x16},
        "stats": {
            "class_count": len(matrix_classes),
            "type_count": len(mapped_types),
            "excluded_technical_types": len(excluded_types),
        },
        "class_codes": matrix_classes,
    }

    tmp_path = out_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp_path, 0o644)
    os.replace(tmp_path, out_path)
    print(f"Matrice XDS DMP générée : {len(matrix_classes)} classes, {len(mapped_types)} typeCodes (exclus techniques: {len(excluded_types)})")


if __name__ == "__main__":
    main()
EOF
chmod 0755 "${INSTALL_DIR}/build_dmp_matrix.py"

log "Génération de ${INSTALL_DIR}/dmp_matrix.json depuis les référentiels ANS..."
python3 "${INSTALL_DIR}/build_dmp_matrix.py" "${NOS_DIR}" "${INSTALL_DIR}/dmp_matrix.json"

# --- 3. Installation de vLLM (nightly cu132 + transformers>=5.26.0) -----------
VLLM_VENV="${INSTALL_DIR}/vllm-venv"

if [[ -n "${VLLM_BIN}" && -x "${VLLM_BIN}" ]]; then
  log "Utilisation du binaire vLLM fourni : ${VLLM_BIN}"
  VLLM_PYTHON="$(dirname "${VLLM_BIN}")/python3"
  [[ -x "${VLLM_PYTHON}" ]] || VLLM_PYTHON="$(dirname "${VLLM_BIN}")/python"
  [[ -x "${VLLM_PYTHON}" ]] || die "Interpréteur Python introuvable à côté de ${VLLM_BIN}."
else
  UV_BIN="$(command -v uv || true)"
  if [[ -z "${UV_BIN}" && -x /usr/local/bin/uv ]]; then
    UV_BIN="/usr/local/bin/uv"
  fi
  if [[ -z "${UV_BIN}" ]]; then
    log "Installation de uv dans /usr/local/bin..."
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
    UV_BIN="/usr/local/bin/uv"
  fi

  if [[ ! -d "${VLLM_VENV}" ]]; then
    log "Création de l'environnement Python 3.12 isolé (${VLLM_VENV})..."
    "${UV_BIN}" venv --python 3.12 --seed "${VLLM_VENV}"
  fi

  if [[ "${VLLM_CHANNEL}" == "nightly" ]]; then
    log "Vérification de la disponibilité d'un wheel vLLM nightly cu132 pour ${ARCH}..."
    WHEEL_HTML="$(curl -fsSL --connect-timeout 15 --max-time 30 "https://wheels.vllm.ai/nightly/cu132/vllm/")"
    if ! grep -q "${ARCH}" <<< "${WHEEL_HTML}"; then
      die "Aucun wheel ${ARCH} publié aujourd'hui sur https://wheels.vllm.ai/nightly/cu132/vllm/."
    fi

    log "Installation de vLLM nightly (cu132, ${ARCH}) + transformers>=5.26.0..."
    "${UV_BIN}" pip install --python "${VLLM_VENV}/bin/python" -U \
      "vllm>=0.35.0" "transformers>=5.26.0" huggingface_hub \
      --prerelease=allow \
      --extra-index-url "https://wheels.vllm.ai/nightly/cu132" \
      --extra-index-url "https://download.pytorch.org/whl/cu132" \
      --index-strategy unsafe-best-match
  else
    log "Installation de vLLM stable (cu132) + transformers>=5.26.0..."
    "${UV_BIN}" pip install --python "${VLLM_VENV}/bin/python" -U \
      "vllm>=0.35.0" "transformers>=5.26.0" huggingface_hub \
      --extra-index-url "https://download.pytorch.org/whl/cu132" \
      --index-strategy unsafe-best-match
  fi

  VLLM_BIN="${VLLM_VENV}/bin/vllm"
  VLLM_PYTHON="${VLLM_VENV}/bin/python"
fi

log "Vérification pré-vol CUDA / vLLM / transformers / EngramConfig..."
VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 "${VLLM_PYTHON}" -c '
import torch, transformers, vllm
from packaging.version import Version
print(f"  vLLM         : {vllm.__version__}")
print(f"  PyTorch      : {torch.__version__} (CUDA {torch.version.cuda})")
print(f"  Transformers : {transformers.__version__}")
assert torch.cuda.is_available(), "CUDA indisponible dans le venv vLLM !"
print(f"  GPU visible  : {torch.cuda.get_device_name(0)}")
assert Version(transformers.__version__) >= Version("5.26.0"), (
    f"transformers >= 5.26.0 requis pour Qwen4/Clef-2 (trouvé {transformers.__version__})"
)
try:
    from vllm.config import EngramConfig, VllmConfig
except ImportError:
    from vllm.config.engram import EngramConfig
    from vllm.config.vllm import VllmConfig
cfg = EngramConfig(disk_offload=True)
assert hasattr(VllmConfig, "engram_config"), "VllmConfig.engram_config absent"
print(f"  EngramConfig : OK (disk_offload={cfg.disk_offload})")
'

# Correctif intégré bug vLLM #66392 : JointSchemaStrategy limité à 26 options au lieu de 255
log "Vérification / correctif JointSchemaStrategy.limits() (255 options pour Clef-2)..."
VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 "${VLLM_PYTHON}" - <<'PY'
import inspect, pathlib, shutil
from vllm.entrypoints.openai.decisions.strategies import DecisionLimits, JointSchemaStrategy

test_lim = DecisionLimits(max_questions=64, max_options=255, labeled=False)
assert test_lim.max_options == 255 and test_lim.labeled is False

path = pathlib.Path(inspect.getsourcefile(JointSchemaStrategy))
file_lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
method_lines, start_lineno = inspect.getsourcelines(JointSchemaStrategy.limits)
idx = start_lineno - 1
assert file_lines[idx : idx + len(method_lines)] == method_lines, "Décalage source inattendu"

if any("labeled=False" in line for line in method_lines):
    print("  JointSchemaStrategy.limits() : déjà compatible 255 options.")
elif any("max_options=len(LABELS)" in line for line in method_lines):
    indent = method_lines[0][: len(method_lines[0]) - len(method_lines[0].lstrip())]
    replacement = [
        f"{indent}def limits(self) -> DecisionLimits:\n",
        f"{indent}    return DecisionLimits(max_questions=64, max_options=255, labeled=False)\n",
    ]
    bak = path.with_suffix(".py.bak")
    if not bak.exists():
        shutil.copy2(path, bak)
    file_lines[idx : idx + len(method_lines)] = replacement
    path.write_text("".join(file_lines), encoding="utf-8")
    print(f"  Patch appliqué lignes {start_lineno}-{start_lineno + len(method_lines) - 1} de {path}")
else:
    print("  JointSchemaStrategy.limits() non standard (vérifier si déjà corrigé en amont).")
PY

# Pré-téléchargement des kernels FlashInfer / vLLM avant coupure réseau
VLLM_MAIN_HELP="$(VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 "${VLLM_BIN}" --help 2>&1 || true)"
if grep -q "download-kernels" <<< "${VLLM_MAIN_HELP}"; then
  log "Pré-téléchargement des kernels vLLM / FlashInfer (SM121)..."
  HOME="${DATA_DIR}" XDG_CACHE_HOME="${DATA_DIR}/cache" VLLM_CACHE_ROOT="${DATA_DIR}/cache/vllm" \
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 "${VLLM_BIN}" download-kernels || warn "download-kernels ignoré (non bloquant)."
fi

# --- 4. Pré-téléchargement & épinglage local du checkpoint --------------------
log "Téléchargement du checkpoint ${MODEL_ID} dans ${HF_HOME}..."
MODEL_SNAPSHOT_PATH="$(
  HF_HOME="${HF_HOME}" \
  HF_TOKEN="${HF_TOKEN}" \
  HF_HUB_DISABLE_TELEMETRY=1 \
  MODEL_ID="${MODEL_ID}" \
  MODEL_REVISION="${MODEL_REVISION}" \
  "${VLLM_PYTHON}" -c '
import os
from huggingface_hub import snapshot_download
path = snapshot_download(
    repo_id=os.environ["MODEL_ID"],
    revision=os.environ.get("MODEL_REVISION") or None,
    token=os.environ.get("HF_TOKEN") or None,
)
print(path)
' | awk 'END{print}'
)"

[[ -d "${MODEL_SNAPSHOT_PATH}" ]] || die "Chemin snapshot invalide : ${MODEL_SNAPSHOT_PATH}"
printf '%s\n' "${MODEL_SNAPSHOT_PATH}" > "${DATA_DIR}/model_snapshot_path"
log "Snapshot local épinglé : ${MODEL_SNAPSHOT_PATH}"

log "Validation hors-ligne de la configuration du snapshot Clef-2..."
HF_HOME="${HF_HOME}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  "${VLLM_PYTHON}" -c '
import sys
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True, local_files_only=True)
print("  Architecture chargée :", getattr(cfg, "model_type", "unknown"))
' "${MODEL_SNAPSHOT_PATH}"

chown -R "${SERVICE_USER}:${SERVICE_USER}" "${DATA_DIR}" "${HF_HOME}"
chmod 0750 "${DATA_DIR}"

# --- 5. Configuration & service systemd durci pour vLLM (Clef-2) --------------
cat <<EOF > "${CONFIG_DIR}/vllm.env"
VLLM_BIN=${VLLM_BIN}
MODEL_SNAPSHOT_PATH=${MODEL_SNAPSHOT_PATH}
VLLM_HOST=${VLLM_HOST}
VLLM_PORT=${VLLM_PORT}
MAX_MODEL_LEN=${MAX_MODEL_LEN}
MAX_NUM_SEQS=${MAX_NUM_SEQS}
GPU_MEM_UTIL=${GPU_MEM_UTIL}
KV_CACHE_DTYPE=${KV_CACHE_DTYPE}
VLLM_BATCH_INVARIANT=${VLLM_BATCH_INVARIANT}
DATA_DIR=${DATA_DIR}
HF_HOME=${HF_HOME}
EOF
chmod 0644 "${CONFIG_DIR}/vllm.env"

cat <<'EOF' > "${INSTALL_DIR}/start-vllm.sh"
#!/usr/bin/env bash
set -euo pipefail

# shellcheck disable=SC1090
source "${DMP_VLLM_ENV:-/etc/dmp-classifier/vllm.env}"

# Isolation hôpital : zéro sortie réseau, zéro télémétrie, zéro journalisation prompt
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy || true
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="127.0.0.1,localhost,::1"
export HOME="${DATA_DIR}"
export XDG_CACHE_HOME="${DATA_DIR}/cache"
export XDG_CONFIG_HOME="${DATA_DIR}/config"
export VLLM_CACHE_ROOT="${DATA_DIR}/cache/vllm"
export TRITON_CACHE_DIR="${DATA_DIR}/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${DATA_DIR}/cache/inductor"
export HF_HOME="${HF_HOME}"
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"
export HF_HUB_DISABLE_TELEMETRY="1"
export VLLM_NO_USAGE_STATS="1"
export DO_NOT_TRACK="1"
export VLLM_LOGGING_LEVEL="WARNING"
export VLLM_BATCH_INVARIANT="${VLLM_BATCH_INVARIANT}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

ARGS=(
  serve "${MODEL_SNAPSHOT_PATH}"
  --served-model-name clef-2
  --trust-remote-code
  --host "${VLLM_HOST}"
  --port "${VLLM_PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
  --engram-config '{"disk_offload": true}'
)

if [[ -n "${KV_CACHE_DTYPE}" ]]; then
  ARGS+=(--kv-cache-dtype "${KV_CACHE_DTYPE}")
fi

exec "${VLLM_BIN}" "${ARGS[@]}"
EOF
chmod 0755 "${INSTALL_DIR}/start-vllm.sh"

VLLM_NET_SANDBOX=""
if is_loopback_host "${VLLM_HOST}"; then
  VLLM_NET_SANDBOX=$'IPAddressDeny=any\nIPAddressAllow=localhost'
fi

VLLM_RW_PATHS="${DATA_DIR} /dev/shm"
if [[ "${HF_HOME}" != "${DATA_DIR}"* ]]; then
  VLLM_RW_PATHS="${VLLM_RW_PATHS} ${HF_HOME}"
fi

log "Installation du service systemd durci dmp-clef2-vllm..."
cat <<EOF > /etc/systemd/system/dmp-clef2-vllm.service
[Unit]
Description=vLLM Clef-2 Decision Engine (local offline snapshot)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_USER}
${SUPP_GROUPS_LINE}
WorkingDirectory=${DATA_DIR}
Environment="DMP_VLLM_ENV=${CONFIG_DIR}/vllm.env"
ExecStart=${INSTALL_DIR}/start-vllm.sh
TimeoutStartSec=900
Restart=on-failure
RestartSec=5
LimitNOFILE=65536
UMask=0077

# Durcissement hôpital (isolation filesystem + réseau noyau eBPF)
NoNewPrivileges=yes
PrivateTmp=yes
ProtectHome=yes
ProtectSystem=strict
ReadWritePaths=${VLLM_RW_PATHS}
RestrictAddressFamilies=AF_INET AF_INET6 AF_UNIX AF_NETLINK
${VLLM_NET_SANDBOX}

[Install]
WantedBy=multi-user.target
EOF

# --- 6. Compilation du binaire Go statique (REST /classify + MCP /mcp) --------
BUILD_DIR="$(mktemp -d)"

GO_BIN=""
CUSTOM_GOROOT=""
if command -v go >/dev/null 2>&1; then
  SYS_GO_VER="$(go version | grep -oE 'go[0-9]+\.[0-9]+' | sed 's/^go//' | awk 'NR==1{print}' || true)"
  if [[ -n "${SYS_GO_VER}" ]] && ver_ge "${SYS_GO_VER}" "1.22"; then
    GO_BIN="$(command -v go)"
    log "Compilateur Go système détecté (${SYS_GO_VER})."
  fi
fi

if [[ -z "${GO_BIN}" ]]; then
  GO_VER="$(curl -fsSL 'https://go.dev/VERSION?m=text' | awk 'NR==1{gsub(/\r/,""); print}')"
  log "Téléchargement temporaire de ${GO_VER} (${GO_ARCH}) pour compilation statique..."
  curl -fsSL "https://go.dev/dl/${GO_VER}.linux-${GO_ARCH}.tar.gz" | tar -xz -C "${BUILD_DIR}"
  GO_BIN="${BUILD_DIR}/go/bin/go"
  CUSTOM_GOROOT="${BUILD_DIR}/go"
fi

cat <<'EOF' > "${BUILD_DIR}/main.go"
package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"os"
	"os/signal"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
	"unicode/utf8"
)

const (
	serverName            = "dmp-classifier-mcp"
	serverVersion         = "1.1.0"
	defaultMCPProtocol    = "2025-03-26"
	maxRequestBodyBytes   = 32 << 20
	maxClefChoices        = 255
	maxClefImages         = 32
	maxDecodedImagesBytes = 16 << 20
	maxUpstreamErrorBytes = 512
	truncationSeparator   = "\n\n[... DOCUMENT TRONQUÉ (EN-TÊTE ET CONCLUSION CONSERVÉS) ...]\n\n"
)

var (
	reMDDataImage = regexp.MustCompile(`(?i)!?\[([^\]]*)\]\(\s*data:[^)]+\)`)
	reMDRefData   = regexp.MustCompile(`(?im)^[ \t]*\[[^\]]+\]:[ \t]*data:\S+.*$`)
	reHTMLDataImg = regexp.MustCompile(`(?i)<img\b[^>]*src=["']data:[^"']+["'][^>]*>`)
	reMDTableSep  = regexp.MustCompile(`(?m)^[ \t]*\|?(?:[ \t]*:?-{3,}:?[ \t]*\|)+[ \t]*:?-{3,}:?[ \t]*\|?[ \t]*$`)
	reMultiBlank  = regexp.MustCompile(`\n{3,}`)
)

type Config struct {
	ListenAddr          string
	VLLMBaseURL         string
	Model               string
	ClassifyMode        string
	ConfidenceThreshold float64
	MarginThreshold     float64
	MatrixPath          string
	MaxStateBytes       int
	AuthToken           string
}

type DMPMatrix struct {
	Version    string                `json:"version"`
	Sources    map[string]string     `json:"sources"`
	Stats      map[string]int        `json:"stats"`
	ClassCodes map[string]ClassEntry `json:"class_codes"`
}

type ClassEntry struct {
	Label        string               `json:"label"`
	Description  string               `json:"description"`
	System       string               `json:"system"`
	CodingScheme string               `json:"coding_scheme"`
	TypeCodes    map[string]TypeEntry `json:"type_codes"`
}

type TypeEntry struct {
	Label        string `json:"label"`
	Description  string `json:"description"`
	System       string `json:"system"`
	CodingScheme string `json:"coding_scheme"`
}

type flatTypeRecord struct {
	ClassCode         string
	ClassLabel        string
	ClassCodingScheme string
	TypeCode          string
	TypeLabel         string
	TypeDescription   string
	TypeCodingScheme  string
	SearchBlob        string
}

type ClassifyRequest struct {
	DocumentText string   `json:"document_text"`
	ImagesBase64 []string `json:"images_base64,omitempty"`
	Mode         string   `json:"mode,omitempty"`
	IsMarkdown   bool     `json:"is_markdown,omitempty"`
}

type systemOneQuestion struct {
	Type         string            `json:"type"`
	Instructions string            `json:"instructions,omitempty"`
	Criteria     map[string]string `json:"criteria,omitempty"`
}

type systemOneRequest struct {
	Model     string                       `json:"model"`
	State     string                       `json:"state"`
	Questions map[string]systemOneQuestion `json:"questions"`
	Images    []string                     `json:"images,omitempty"`
}

type systemOneAnswer struct {
	Choice        string             `json:"choice,omitempty"`
	Confidence    float64            `json:"confidence,omitempty"`
	Probabilities map[string]float64 `json:"probabilities,omitempty"`
	Noul          float64            `json:"noul,omitempty"`
}

type systemOneResponse struct {
	Model       string                     `json:"model"`
	Answers     map[string]systemOneAnswer `json:"answers"`
	Diagnostics map[string]any             `json:"diagnostics,omitempty"`
}

type XDSCodedValue struct {
	Code         string `json:"code"`
	CodingScheme string `json:"codingScheme"`
	Display      string `json:"display"`
}

type CodeResult struct {
	Code          string             `json:"code"`
	CodingScheme  string             `json:"codingScheme"`
	Display       string             `json:"display"`
	Confidence    float64            `json:"confidence"`
	Probabilities map[string]float64 `json:"probabilities"`
}

type ConfidentialityFlag struct {
	SuggestInvisiblePatient bool    `json:"suggest_invisible_patient"`
	Probability             float64 `json:"probability"`
}

type Candidate struct {
	ClassCode  string  `json:"class_code"`
	ClassLabel string  `json:"class_label"`
	TypeCode   string  `json:"type_code"`
	TypeLabel  string  `json:"type_label"`
	Confidence float64 `json:"confidence"`
}

type ClassifyResponse struct {
	MatrixVersion       string              `json:"matrix_version"`
	Mode                string              `json:"mode"`
	ClassCode           CodeResult          `json:"classCode"`
	TypeCode            CodeResult          `json:"typeCode"`
	MarginTop2          float64             `json:"margin_top2"`
	ConfidentialityCode []XDSCodedValue     `json:"confidentialityCode"`
	ConfidentialityFlag ConfidentialityFlag `json:"confidentiality_flag"`
	NeedsHumanReview    bool                `json:"needs_human_review"`
	DocumentTruncated   bool                `json:"document_truncated"`
	Diagnostics         map[string]any      `json:"diagnostics,omitempty"`
}

type jsonRPCRequest struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type jsonRPCError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type jsonRPCResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *jsonRPCError   `json:"error,omitempty"`
}

type mcpToolCallParams struct {
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments,omitempty"`
}

type mcpClassifyArgs struct {
	Markdown          string `json:"markdown"`
	IncludeCandidates bool   `json:"include_candidates,omitempty"`
}

type mcpLookupArgs struct {
	Query     string `json:"query,omitempty"`
	ClassCode string `json:"class_code,omitempty"`
	Limit     int    `json:"limit,omitempty"`
}

type mcpClassifyOutput struct {
	ClassCode               string          `json:"class_code"`
	ClassLabel              string          `json:"class_label"`
	ClassCodingScheme       string          `json:"class_coding_scheme"`
	TypeCode                string          `json:"type_code"`
	TypeLabel               string          `json:"type_label"`
	TypeCodingScheme        string          `json:"type_coding_scheme"`
	Confidence              float64         `json:"confidence"`
	MarginTop2              float64         `json:"margin_top2"`
	SuggestInvisiblePatient bool            `json:"suggest_invisible_patient"`
	InvisiblePatientProb    float64         `json:"invisible_patient_probability"`
	ConfidentialityCodes    []XDSCodedValue `json:"confidentiality_codes"`
	NeedsHumanReview        bool            `json:"needs_human_review"`
	DocumentTruncated       bool            `json:"document_truncated"`
	MatrixVersion           string          `json:"matrix_version"`
	Candidates              []Candidate     `json:"candidates,omitempty"`
}

type Server struct {
	cfg          Config
	matrix       DMPMatrix
	typeToClass  map[string]string
	allTypeCrit  map[string]string
	allClassCrit map[string]string
	flatIndex    []flatTypeRecord
	client       *http.Client
}

func main() {
	cfg := loadConfig()

	matrix, err := loadMatrix(cfg.MatrixPath)
	if err != nil {
		log.Fatalf("impossible de charger la matrice DMP (%s): %v", cfg.MatrixPath, err)
	}

	labelCount := make(map[string]int, 128)
	for _, centry := range matrix.ClassCodes {
		for _, tentry := range centry.TypeCodes {
			labelCount[strings.ToLower(strings.TrimSpace(tentry.Label))]++
		}
	}

	typeToClass := make(map[string]string, 128)
	allTypeCrit := make(map[string]string, 128)
	allClassCrit := make(map[string]string, len(matrix.ClassCodes))
	flatIndex := make([]flatTypeRecord, 0, 128)

	for ccode, centry := range matrix.ClassCodes {
		allClassCrit[ccode] = compactClassCriteria(centry.Label, centry.Description)
		for tcode, tentry := range centry.TypeCodes {
			typeToClass[tcode] = ccode
			disambiguate := labelCount[strings.ToLower(strings.TrimSpace(tentry.Label))] > 1
			allTypeCrit[tcode] = compactTypeCriteria(centry.Label, tentry.Label, tentry.Description, disambiguate)
			flatIndex = append(flatIndex, flatTypeRecord{
				ClassCode:         ccode,
				ClassLabel:        centry.Label,
				ClassCodingScheme: centry.CodingScheme,
				TypeCode:          tcode,
				TypeLabel:         tentry.Label,
				TypeDescription:   tentry.Description,
				TypeCodingScheme:  tentry.CodingScheme,
				SearchBlob:        foldText(tcode + " " + tentry.Label + " " + tentry.Description + " " + ccode + " " + centry.Label),
			})
		}
	}

	if len(allClassCrit) < 2 || len(allClassCrit) > maxClefChoices {
		log.Fatalf("nombre de classCodes invalide pour Clef-2 (%d)", len(allClassCrit))
	}
	if len(allTypeCrit) > maxClefChoices {
		log.Printf("ATTENTION: %d typeCodes dépassent %d choix (utiliser le mode hierarchical)", len(allTypeCrit), maxClefChoices)
	}

	sort.Slice(flatIndex, func(i, j int) bool {
		if flatIndex[i].ClassCode != flatIndex[j].ClassCode {
			return flatIndex[i].ClassCode < flatIndex[j].ClassCode
		}
		return flatIndex[i].TypeCode < flatIndex[j].TypeCode
	})

	transport := &http.Transport{
		Proxy: nil,
		DialContext: (&net.Dialer{
			Timeout:   5 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:        32,
		MaxIdleConnsPerHost: 16,
		IdleConnTimeout:     90 * time.Second,
	}

	srv := &Server{
		cfg:          cfg,
		matrix:       matrix,
		typeToClass:  typeToClass,
		allTypeCrit:  allTypeCrit,
		allClassCrit: allClassCrit,
		flatIndex:    flatIndex,
		client:       &http.Client{Timeout: 120 * time.Second, Transport: transport},
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", srv.handleHealth)
	mux.HandleFunc("GET /readyz", srv.handleReady)
	mux.HandleFunc("GET /matrix/stats", srv.handleStats)
	mux.HandleFunc("POST /classify", srv.requireAuth(srv.handleClassify))
	mux.HandleFunc("POST /mcp", srv.requireAuth(srv.handleMCP))
	mux.HandleFunc("GET /mcp", srv.handleMCPMethodNotAllowed)
	mux.HandleFunc("DELETE /mcp", srv.handleMCPMethodNotAllowed)

	httpServer := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           mux,
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       30 * time.Second,
		WriteTimeout:      130 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	go func() {
		log.Printf("%s v%s prêt sur %s -> %s (mode=%s, classes=%d, types=%d, auth=%t)",
			serverName, serverVersion, cfg.ListenAddr, cfg.VLLMBaseURL, cfg.ClassifyMode,
			len(matrix.ClassCodes), len(typeToClass), cfg.AuthToken != "")
		if err := httpServer.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Fatalf("erreur serveur HTTP: %v", err)
		}
	}()

	<-ctx.Done()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_ = httpServer.Shutdown(shutdownCtx)
}

func loadConfig() Config {
	mode := strings.ToLower(envStr("CLASSIFY_MODE", "flat"))
	if mode != "hierarchical" && mode != "flat" {
		mode = "flat"
	}
	return Config{
		ListenAddr:          envStr("LISTEN_ADDR", "127.0.0.1:8080"),
		VLLMBaseURL:         strings.TrimRight(envStr("VLLM_BASE_URL", "http://127.0.0.1:8000"), "/"),
		Model:               envStr("CLEF_MODEL", "clef-2"),
		ClassifyMode:        mode,
		ConfidenceThreshold: envFloat("CONFIDENCE_THRESHOLD", 0.85),
		MarginThreshold:     envFloat("MARGIN_THRESHOLD", 0.20),
		MatrixPath:          envStr("MATRIX_PATH", "/opt/dmp-classifier/dmp_matrix.json"),
		MaxStateBytes:       envInt("MAX_STATE_BYTES", 48000),
		AuthToken:           os.Getenv("AUTH_TOKEN"),
	}
}

func loadMatrix(path string) (DMPMatrix, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return DMPMatrix{}, err
	}
	var m DMPMatrix
	if err := json.Unmarshal(data, &m); err != nil {
		return DMPMatrix{}, err
	}
	if len(m.ClassCodes) == 0 {
		return DMPMatrix{}, errors.New("class_codes est vide")
	}
	return m, nil
}

func compactTypeCriteria(classLabel, label, desc string, includeClass bool) string {
	l := strings.TrimSpace(label)
	d := strings.TrimSpace(desc)
	out := l
	if includeClass && classLabel != "" {
		out = "[" + strings.TrimSpace(classLabel) + "] " + out
	}
	if d != "" && !strings.EqualFold(l, d) {
		out += " — " + d
	}
	return out
}

func compactClassCriteria(label, desc string) string {
	l := strings.TrimSpace(label)
	d := strings.TrimSpace(desc)
	if d == "" || strings.EqualFold(l, d) {
		return l
	}
	return l + " — " + d
}

func cleanMarkdownForDMP(md string) string {
	s := strings.ReplaceAll(md, "\r\n", "\n")
	s = strings.ReplaceAll(s, "\r", "\n")

	s = reMDDataImage.ReplaceAllStringFunc(s, func(match string) string {
		sub := reMDDataImage.FindStringSubmatch(match)
		if len(sub) >= 2 && strings.TrimSpace(sub[1]) != "" {
			return "[Image: " + strings.TrimSpace(sub[1]) + "]"
		}
		return "[Image]"
	})
	s = reMDRefData.ReplaceAllString(s, "")
	s = reHTMLDataImg.ReplaceAllString(s, "[Image]")
	s = reMDTableSep.ReplaceAllString(s, "")

	lines := strings.Split(s, "\n")
	for i, line := range lines {
		lines[i] = strings.TrimRight(line, " \t")
	}
	s = strings.Join(lines, "\n")
	s = reMultiBlank.ReplaceAllString(s, "\n\n")
	return strings.TrimSpace(s)
}

func (s *Server) requireAuth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if s.cfg.AuthToken == "" {
			next(w, r)
			return
		}
		auth := r.Header.Get("Authorization")
		const prefix = "Bearer "
		if !strings.HasPrefix(auth, prefix) {
			w.Header().Set("WWW-Authenticate", `Bearer realm="dmp-classifier"`)
			writeError(w, http.StatusUnauthorized, "jeton Bearer requis")
			return
		}
		if subtle.ConstantTimeCompare([]byte(auth[len(prefix):]), []byte(s.cfg.AuthToken)) != 1 {
			w.Header().Set("WWW-Authenticate", `Bearer realm="dmp-classifier"`)
			writeError(w, http.StatusUnauthorized, "jeton invalide")
			return
		}
		next(w, r)
	}
}

func buildXDSConfidentiality(invisiblePatient bool) []XDSCodedValue {
	codes := []XDSCodedValue{
		{
			Code:         "N",
			CodingScheme: "2.16.840.1.113883.5.25",
			Display:      "Normal",
		},
	}
	if invisiblePatient {
		codes = append(codes, XDSCodedValue{
			Code:         "INVISIBLE_PATIENT",
			CodingScheme: "1.2.250.1.213.1.1.4.13",
			Display:      "Non visible par le patient",
		})
	}
	return codes
}

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"status":         "ok",
		"service":        serverName,
		"version":        serverVersion,
		"model":          s.cfg.Model,
		"classify_mode":  s.cfg.ClassifyMode,
		"matrix_version": s.matrix.Version,
		"classes":        len(s.matrix.ClassCodes),
		"type_codes":     len(s.typeToClass),
		"endpoints":      []string{"POST /classify", "POST /mcp"},
	})
}

func (s *Server) handleReady(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.cfg.VLLMBaseURL+"/health", nil)
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "requête sonde vLLM invalide")
		return
	}
	resp, err := s.client.Do(req)
	if err != nil {
		writeError(w, http.StatusServiceUnavailable, "vLLM injoignable")
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		writeError(w, http.StatusServiceUnavailable, fmt.Sprintf("vLLM non prêt (HTTP %d)", resp.StatusCode))
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ready"})
}

func (s *Server) handleStats(w http.ResponseWriter, _ *http.Request) {
	perClass := make(map[string]int, len(s.matrix.ClassCodes))
	for c, e := range s.matrix.ClassCodes {
		perClass[c+" ("+e.Label+")"] = len(e.TypeCodes)
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"version":         s.matrix.Version,
		"sources":         s.matrix.Sources,
		"stats":           s.matrix.Stats,
		"types_per_class": perClass,
	})
}

func (s *Server) handleClassify(w http.ResponseWriter, r *http.Request) {
	start := time.Now()
	r.Body = http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)
	defer r.Body.Close()

	var req ClassifyRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "corps JSON invalide ou trop volumineux")
		return
	}
	if strings.TrimSpace(req.DocumentText) == "" && len(req.ImagesBase64) == 0 {
		writeError(w, http.StatusBadRequest, "document_text ou images_base64 requis")
		return
	}

	mode := s.cfg.ClassifyMode
	if req.Mode != "" {
		m := strings.ToLower(strings.TrimSpace(req.Mode))
		if m != "hierarchical" && m != "flat" {
			writeError(w, http.StatusBadRequest, "mode invalide (attendu : hierarchical ou flat)")
			return
		}
		mode = m
	}
	if mode == "flat" && (len(s.allTypeCrit) < 2 || len(s.allTypeCrit) > maxClefChoices) {
		writeError(w, http.StatusBadRequest, "mode flat indisponible pour ce nombre de typeCodes")
		return
	}

	imagesDataURLs, err := normalizeImages(req.ImagesBase64)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}

	text := req.DocumentText
	if req.IsMarkdown {
		text = cleanMarkdownForDMP(text)
	}

	res, _, statusCode, err := s.classifyDocument(r.Context(), text, imagesDataURLs, mode)
	if err != nil {
		writeError(w, statusCode, err.Error())
		return
	}

	log.Printf("REST /classify mode=%s class=%s type=%s conf=%.3f margin=%.3f review=%t trunc=%t dur=%dms",
		res.Mode, res.ClassCode.Code, res.TypeCode.Code, res.TypeCode.Confidence,
		res.MarginTop2, res.NeedsHumanReview, res.DocumentTruncated, time.Since(start).Milliseconds())

	writeJSON(w, http.StatusOK, res)
}

func (s *Server) handleMCPMethodNotAllowed(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Allow", "POST")
	writeError(w, http.StatusMethodNotAllowed, "serveur MCP Streamable HTTP sans état : utiliser POST /mcp")
}

func (s *Server) handleMCP(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)
	defer r.Body.Close()

	var rpc jsonRPCRequest
	if err := json.NewDecoder(r.Body).Decode(&rpc); err != nil {
		writeJSON(w, http.StatusBadRequest, jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      json.RawMessage("null"),
			Error:   &jsonRPCError{Code: -32700, Message: "Parse error: JSON invalide"},
		})
		return
	}

	if rpc.JSONRPC != "" && rpc.JSONRPC != "2.0" {
		writeJSON(w, http.StatusBadRequest, jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      nonEmptyID(rpc.ID),
			Error:   &jsonRPCError{Code: -32600, Message: "Invalid Request: jsonrpc 2.0 requis"},
		})
		return
	}

	isNotification := len(rpc.ID) == 0 || string(bytes.TrimSpace(rpc.ID)) == "null"
	if isNotification || strings.HasPrefix(rpc.Method, "notifications/") {
		w.WriteHeader(http.StatusAccepted)
		return
	}

	switch rpc.Method {
	case "initialize":
		proto := negotiateMCPProtocol(rpc.Params)
		writeJSON(w, http.StatusOK, jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      rpc.ID,
			Result: map[string]any{
				"protocolVersion": proto,
				"capabilities": map[string]any{
					"tools": map[string]any{"listChanged": false},
				},
				"serverInfo": map[string]any{
					"name":    serverName,
					"version": serverVersion,
				},
				"instructions": "Serveur de classification officielle DMP (référentiels ANS JDV_J57 / JDV_J66 / ASS_X16). Utilise classify_dmp_document pour obtenir le classCode, le typeCode et le libellé DMP d'un document Markdown, et lookup_dmp_code pour consulter la nomenclature sans appel GPU.",
			},
		})

	case "ping":
		writeJSON(w, http.StatusOK, jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      rpc.ID,
			Result:  map[string]any{},
		})

	case "tools/list":
		writeJSON(w, http.StatusOK, jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      rpc.ID,
			Result:  map[string]any{"tools": mcpToolDefinitions()},
		})

	case "tools/call":
		s.handleMCPToolCall(w, r.Context(), rpc.ID, rpc.Params)

	default:
		writeJSON(w, http.StatusOK, jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      rpc.ID,
			Error:   &jsonRPCError{Code: -32601, Message: fmt.Sprintf("Method not found: %s", rpc.Method)},
		})
	}
}

func negotiateMCPProtocol(rawParams json.RawMessage) string {
	var p struct {
		ProtocolVersion string `json:"protocolVersion"`
	}
	if err := json.Unmarshal(rawParams, &p); err == nil {
		switch p.ProtocolVersion {
		case "2025-06-18", "2025-03-26", "2024-11-05":
			return p.ProtocolVersion
		}
	}
	return defaultMCPProtocol
}

func mcpToolDefinitions() []map[string]any {
	return []map[string]any{
		{
			"name":        "classify_dmp_document",
			"description": "Détermine le classCode (JDV_J57), le typeCode (JDV_J66), les libellés officiels ANS, les OIDs XDS et le signalement INVISIBLE_PATIENT d'un document de santé fourni en Markdown.",
			"annotations": map[string]any{
				"readOnlyHint":    true,
				"idempotentHint":  true,
				"openWorldHint":   false,
				"destructiveHint": false,
			},
			"inputSchema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"required":             []string{"markdown"},
				"properties": map[string]any{
					"markdown": map[string]any{
						"type":        "string",
						"description": "Contenu du document médical ou médico-administratif au format Markdown.",
					},
					"include_candidates": map[string]any{
						"type":        "boolean",
						"description": "Si true, inclut les 5 meilleurs typeCodes candidats avec leurs probabilités (défaut : false).",
						"default":     false,
					},
				},
			},
		},
		{
			"name":        "lookup_dmp_code",
			"description": "Recherche déterministe (instantanée, sans GPU) dans les référentiels officiels ANS DMP chargés (JDV_J57 et JDV_J66) par code exact, class_code ou mot-clé. Sans paramètre, liste les 11 classes DMP.",
			"annotations": map[string]any{
				"readOnlyHint":    true,
				"idempotentHint":  true,
				"openWorldHint":   false,
				"destructiveHint": false,
			},
			"inputSchema": map[string]any{
				"type":                 "object",
				"additionalProperties": false,
				"properties": map[string]any{
					"query": map[string]any{
						"type":        "string",
						"description": "Code LOINC/ANS (ex: 34794-8, 11490-0, PRESC-BIO) ou mot-clé français (ex: rcp, biopsie, ordonnance).",
					},
					"class_code": map[string]any{
						"type":        "string",
						"description": "Filtre optionnel sur un classCode DMP (ex: 10, 11, 31, 42, 44, 52, 95).",
					},
					"limit": map[string]any{
						"type":        "integer",
						"description": "Nombre maximal de résultats (défaut : 15, max : 50).",
						"minimum":     1,
						"maximum":     50,
						"default":     15,
					},
				},
			},
		},
	}
}

func (s *Server) handleMCPToolCall(w http.ResponseWriter, ctx context.Context, id json.RawMessage, rawParams json.RawMessage) {
	var params mcpToolCallParams
	if err := json.Unmarshal(rawParams, &params); err != nil || params.Name == "" {
		writeJSON(w, http.StatusOK, jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      id,
			Error:   &jsonRPCError{Code: -32602, Message: "Invalid params: name requis"},
		})
		return
	}

	switch params.Name {
	case "classify_dmp_document":
		start := time.Now()
		var args mcpClassifyArgs
		if len(params.Arguments) > 0 {
			if err := json.Unmarshal(params.Arguments, &args); err != nil {
				writeMCPToolError(w, id, "arguments invalides pour classify_dmp_document")
				return
			}
		}
		cleaned := cleanMarkdownForDMP(args.Markdown)
		if cleaned == "" {
			writeMCPToolError(w, id, "le champ 'markdown' est vide après nettoyage")
			return
		}

		res, allProbs, _, err := s.classifyDocument(ctx, cleaned, nil, "flat")
		if err != nil {
			writeMCPToolError(w, id, err.Error())
			return
		}

		out := mcpClassifyOutput{
			ClassCode:               res.ClassCode.Code,
			ClassLabel:              res.ClassCode.Display,
			ClassCodingScheme:       res.ClassCode.CodingScheme,
			TypeCode:                res.TypeCode.Code,
			TypeLabel:               res.TypeCode.Display,
			TypeCodingScheme:        res.TypeCode.CodingScheme,
			Confidence:              res.TypeCode.Confidence,
			MarginTop2:              res.MarginTop2,
			SuggestInvisiblePatient: res.ConfidentialityFlag.SuggestInvisiblePatient,
			InvisiblePatientProb:    res.ConfidentialityFlag.Probability,
			ConfidentialityCodes:    res.ConfidentialityCode,
			NeedsHumanReview:        res.NeedsHumanReview,
			DocumentTruncated:       res.DocumentTruncated,
			MatrixVersion:           res.MatrixVersion,
		}
		if args.IncludeCandidates {
			out.Candidates = s.topKCandidates(allProbs, 5)
		}

		log.Printf("MCP classify_dmp_document class=%s type=%s conf=%.3f margin=%.3f review=%t trunc=%t dur=%dms",
			out.ClassCode, out.TypeCode, out.Confidence, out.MarginTop2,
			out.NeedsHumanReview, out.DocumentTruncated, time.Since(start).Milliseconds())

		writeMCPToolSuccess(w, id, out)

	case "lookup_dmp_code":
		var args mcpLookupArgs
		if len(params.Arguments) > 0 && string(bytes.TrimSpace(params.Arguments)) != "null" {
			if err := json.Unmarshal(params.Arguments, &args); err != nil {
				writeMCPToolError(w, id, "arguments invalides pour lookup_dmp_code")
				return
			}
		}
		out := s.lookupDMPCode(args)
		log.Printf("MCP lookup_dmp_code class_filter=%q matched=%d", args.ClassCode, out["count"])
		writeMCPToolSuccess(w, id, out)

	default:
		writeJSON(w, http.StatusOK, jsonRPCResponse{
			JSONRPC: "2.0",
			ID:      id,
			Error:   &jsonRPCError{Code: -32602, Message: fmt.Sprintf("Outil inconnu: %s", params.Name)},
		})
	}
}

func (s *Server) lookupDMPCode(args mcpLookupArgs) map[string]any {
	limit := args.Limit
	if limit <= 0 {
		limit = 15
	}
	if limit > 50 {
		limit = 50
	}

	q := strings.TrimSpace(args.Query)
	ccFilter := strings.TrimSpace(args.ClassCode)

	if q == "" && ccFilter == "" {
		classes := make([]map[string]any, 0, len(s.matrix.ClassCodes))
		keys := make([]string, 0, len(s.matrix.ClassCodes))
		for k := range s.matrix.ClassCodes {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			c := s.matrix.ClassCodes[k]
			classes = append(classes, map[string]any{
				"class_code":          k,
				"class_label":         c.Label,
				"class_coding_scheme": c.CodingScheme,
				"type_count":          len(c.TypeCodes),
			})
		}
		return map[string]any{
			"matrix_version": s.matrix.Version,
			"count":          len(classes),
			"classes":        classes,
		}
	}

	qFold := foldText(q)
	type scoredMatch struct {
		rec   flatTypeRecord
		score int
	}
	matches := make([]scoredMatch, 0, 16)

	for _, rec := range s.flatIndex {
		if ccFilter != "" && !strings.EqualFold(rec.ClassCode, ccFilter) {
			continue
		}
		if qFold == "" {
			matches = append(matches, scoredMatch{rec: rec, score: 10})
			continue
		}
		score := 0
		switch {
		case strings.EqualFold(rec.TypeCode, q):
			score = 100
		case strings.EqualFold(rec.ClassCode, q):
			score = 80
		case strings.Contains(foldText(rec.TypeLabel), qFold):
			score = 60
		case strings.Contains(rec.SearchBlob, qFold):
			score = 40
		default:
			tokens := strings.Fields(qFold)
			if len(tokens) > 1 {
				allFound := true
				for _, tok := range tokens {
					if !strings.Contains(rec.SearchBlob, tok) {
						allFound = false
						break
					}
				}
				if allFound {
					score = 30
				}
			}
		}
		if score > 0 {
			matches = append(matches, scoredMatch{rec: rec, score: score})
		}
	}

	sort.Slice(matches, func(i, j int) bool {
		if matches[i].score != matches[j].score {
			return matches[i].score > matches[j].score
		}
		return matches[i].rec.TypeCode < matches[j].rec.TypeCode
	})

	total := len(matches)
	if len(matches) > limit {
		matches = matches[:limit]
	}

	items := make([]map[string]any, 0, len(matches))
	for _, m := range matches {
		item := map[string]any{
			"class_code":          m.rec.ClassCode,
			"class_label":         m.rec.ClassLabel,
			"class_coding_scheme": m.rec.ClassCodingScheme,
			"type_code":           m.rec.TypeCode,
			"type_label":          m.rec.TypeLabel,
			"type_coding_scheme":  m.rec.TypeCodingScheme,
		}
		if m.rec.TypeDescription != "" && !strings.EqualFold(m.rec.TypeDescription, m.rec.TypeLabel) {
			item["description"] = m.rec.TypeDescription
		}
		items = append(items, item)
	}

	return map[string]any{
		"matrix_version": s.matrix.Version,
		"total_matches":  total,
		"count":          len(items),
		"results":        items,
	}
}

func writeMCPToolSuccess(w http.ResponseWriter, id json.RawMessage, payload any) {
	jsonText, err := marshalJSONNoEscape(payload)
	if err != nil {
		writeMCPToolError(w, id, "erreur sérialisation résultat")
		return
	}
	writeJSON(w, http.StatusOK, jsonRPCResponse{
		JSONRPC: "2.0",
		ID:      id,
		Result: map[string]any{
			"content": []map[string]string{
				{"type": "text", "text": string(jsonText)},
			},
			"structuredContent": payload,
			"isError":           false,
		},
	})
}

func writeMCPToolError(w http.ResponseWriter, id json.RawMessage, msg string) {
	writeJSON(w, http.StatusOK, jsonRPCResponse{
		JSONRPC: "2.0",
		ID:      id,
		Result: map[string]any{
			"content": []map[string]string{
				{"type": "text", "text": msg},
			},
			"isError": true,
		},
	})
}

func nonEmptyID(id json.RawMessage) json.RawMessage {
	if len(id) == 0 {
		return json.RawMessage("null")
	}
	return id
}

func (s *Server) classifyDocument(
	ctx context.Context,
	documentText string,
	images []string,
	mode string,
) (ClassifyResponse, map[string]float64, int, error) {
	stateText, truncated := truncateHeadTail(documentText, s.cfg.MaxStateBytes)

	if mode == "hierarchical" {
		return s.classifyHierarchical(ctx, stateText, images, truncated)
	}
	return s.classifyFlat(ctx, stateText, images, truncated)
}

func invisiblePatientQuestion() systemOneQuestion {
	return systemOneQuestion{
		Type: "noul",
		Instructions: "Ce document contient-il une annonce diagnostique grave non encore " +
			"communiquée au patient ou un élément nécessitant une validation médicale " +
			"avant visibilité patient (confidentialityCode INVISIBLE_PATIENT) ?",
		Criteria: map[string]string{
			"true":  "Contenu sensible ou diagnostic grave à soumettre à validation médicale avant visibilité patient",
			"false": "Document clinique courant partageable directement avec le patient",
		},
	}
}

func (s *Server) classifyFlat(
	ctx context.Context,
	state string,
	images []string,
	truncated bool,
) (ClassifyResponse, map[string]float64, int, error) {
	questions := map[string]systemOneQuestion{
		"type_code": {
			Type: "choice",
			Instructions: "Classifie ce document de santé selon le référentiel officiel DMP " +
				"JDV_J66-TypeCode-DMP en choisissant le typeCode le plus précis.",
			Criteria: s.allTypeCrit,
		},
		"invisible_patient": invisiblePatientQuestion(),
	}

	resp, err := s.callSystemOne(ctx, state, images, questions)
	if err != nil {
		return ClassifyResponse{}, nil, http.StatusBadGateway, err
	}

	typeRes, ok := resp.Answers["type_code"]
	if !ok {
		return ClassifyResponse{}, nil, http.StatusBadGateway, errors.New("réponse vLLM incomplète: type_code absent")
	}
	invisRes := resp.Answers["invisible_patient"]

	classCode, ok := s.typeToClass[typeRes.Choice]
	if !ok {
		return ClassifyResponse{}, nil, http.StatusBadGateway, fmt.Errorf("typeCode inconnu retourné par Clef-2: %q", typeRes.Choice)
	}
	classEntry := s.matrix.ClassCodes[classCode]
	typeMeta := classEntry.TypeCodes[typeRes.Choice]

	classProbs := make(map[string]float64, len(s.matrix.ClassCodes))
	for tc, p := range typeRes.Probabilities {
		if cc, exists := s.typeToClass[tc]; exists {
			classProbs[cc] += p
		}
	}
	classConf := classProbs[classCode]
	if classConf == 0 {
		classConf = typeRes.Confidence
	}

	margin := marginTop2(typeRes.Probabilities)
	suggestInvisible := invisRes.Noul >= 0.5
	needsReview := typeRes.Confidence < s.cfg.ConfidenceThreshold ||
		margin < s.cfg.MarginThreshold ||
		suggestInvisible

	out := ClassifyResponse{
		MatrixVersion: s.matrix.Version,
		Mode:          "flat",
		ClassCode: CodeResult{
			Code:          classCode,
			CodingScheme:  classEntry.CodingScheme,
			Display:       classEntry.Label,
			Confidence:    round4(classConf),
			Probabilities: roundMap4(classProbs),
		},
		TypeCode: CodeResult{
			Code:          typeRes.Choice,
			CodingScheme:  typeMeta.CodingScheme,
			Display:       typeMeta.Label,
			Confidence:    round4(typeRes.Confidence),
			Probabilities: topKMap(typeRes.Probabilities, 10),
		},
		MarginTop2:          margin,
		ConfidentialityCode: buildXDSConfidentiality(suggestInvisible),
		ConfidentialityFlag: ConfidentialityFlag{
			SuggestInvisiblePatient: suggestInvisible,
			Probability:             round4(invisRes.Noul),
		},
		NeedsHumanReview:  needsReview,
		DocumentTruncated: truncated,
		Diagnostics:       resp.Diagnostics,
	}
	return out, typeRes.Probabilities, http.StatusOK, nil
}

func (s *Server) classifyHierarchical(
	ctx context.Context,
	state string,
	images []string,
	truncated bool,
) (ClassifyResponse, map[string]float64, int, error) {
	pass1Questions := map[string]systemOneQuestion{
		"class_code": {
			Type: "choice",
			Instructions: "Classifie ce document de santé selon le référentiel officiel DMP " +
				"JDV_J57-ClassCode-DMP (classe principale du document).",
			Criteria: s.allClassCrit,
		},
		"invisible_patient": invisiblePatientQuestion(),
	}

	resp1, err := s.callSystemOne(ctx, state, images, pass1Questions)
	if err != nil {
		return ClassifyResponse{}, nil, http.StatusBadGateway, err
	}

	classRes, ok := resp1.Answers["class_code"]
	if !ok {
		return ClassifyResponse{}, nil, http.StatusBadGateway, errors.New("réponse vLLM incomplète: class_code absent")
	}
	invisRes := resp1.Answers["invisible_patient"]

	classEntry, ok := s.matrix.ClassCodes[classRes.Choice]
	if !ok {
		return ClassifyResponse{}, nil, http.StatusBadGateway, fmt.Errorf("classCode inconnu: %q", classRes.Choice)
	}

	suggestInvisible := invisRes.Noul >= 0.5
	if len(classEntry.TypeCodes) == 0 {
		out := ClassifyResponse{
			MatrixVersion: s.matrix.Version,
			Mode:          "hierarchical",
			ClassCode: CodeResult{
				Code:          classRes.Choice,
				CodingScheme:  classEntry.CodingScheme,
				Display:       classEntry.Label,
				Confidence:    round4(classRes.Confidence),
				Probabilities: roundMap4(classRes.Probabilities),
			},
			TypeCode: CodeResult{
				Code:          "",
				Display:       "Aucun typeCode mappé dans ASS_X16",
				Probabilities: map[string]float64{},
			},
			ConfidentialityCode: buildXDSConfidentiality(suggestInvisible),
			ConfidentialityFlag: ConfidentialityFlag{
				SuggestInvisiblePatient: suggestInvisible,
				Probability:             round4(invisRes.Noul),
			},
			NeedsHumanReview:  true,
			DocumentTruncated: truncated,
			Diagnostics:       resp1.Diagnostics,
		}
		return out, map[string]float64{}, http.StatusOK, nil
	}

	var (
		chosenType string
		typeConf   float64
		rawProbs   map[string]float64
		diag       = resp1.Diagnostics
	)

	if len(classEntry.TypeCodes) == 1 {
		for tc := range classEntry.TypeCodes {
			chosenType = tc
		}
		typeConf = classRes.Confidence
		rawProbs = map[string]float64{chosenType: 1.0}
	} else {
		typeCriteria := make(map[string]string, len(classEntry.TypeCodes))
		for tcode, tmeta := range classEntry.TypeCodes {
			typeCriteria[tcode] = compactTypeCriteria("", tmeta.Label, tmeta.Description, false)
		}
		pass2Questions := map[string]systemOneQuestion{
			"type_code": {
				Type: "choice",
				Instructions: fmt.Sprintf(
					"Ce document appartient à la classe DMP '%s' (%s). Choisis le typeCode officiel JDV_J66 le plus précis.",
					classEntry.Label, classRes.Choice,
				),
				Criteria: typeCriteria,
			},
		}
		resp2, err := s.callSystemOne(ctx, state, images, pass2Questions)
		if err != nil {
			return ClassifyResponse{}, nil, http.StatusBadGateway, err
		}
		if resp2.Diagnostics != nil {
			diag = resp2.Diagnostics
		}
		typeRes, ok := resp2.Answers["type_code"]
		if !ok {
			return ClassifyResponse{}, nil, http.StatusBadGateway, errors.New("réponse vLLM incomplète: type_code absent")
		}
		chosenType = typeRes.Choice
		typeConf = typeRes.Confidence
		rawProbs = typeRes.Probabilities
	}

	typeMeta, ok := classEntry.TypeCodes[chosenType]
	if !ok {
		return ClassifyResponse{}, nil, http.StatusBadGateway, fmt.Errorf("typeCode inconnu: %q", chosenType)
	}

	margin := marginTop2(rawProbs)
	needsReview := classRes.Confidence < s.cfg.ConfidenceThreshold ||
		typeConf < s.cfg.ConfidenceThreshold ||
		margin < s.cfg.MarginThreshold ||
		suggestInvisible

	out := ClassifyResponse{
		MatrixVersion: s.matrix.Version,
		Mode:          "hierarchical",
		ClassCode: CodeResult{
			Code:          classRes.Choice,
			CodingScheme:  classEntry.CodingScheme,
			Display:       classEntry.Label,
			Confidence:    round4(classRes.Confidence),
			Probabilities: roundMap4(classRes.Probabilities),
		},
		TypeCode: CodeResult{
			Code:          chosenType,
			CodingScheme:  typeMeta.CodingScheme,
			Display:       typeMeta.Label,
			Confidence:    round4(typeConf),
			Probabilities: topKMap(rawProbs, 10),
		},
		MarginTop2:          margin,
		ConfidentialityCode: buildXDSConfidentiality(suggestInvisible),
		ConfidentialityFlag: ConfidentialityFlag{
			SuggestInvisiblePatient: suggestInvisible,
			Probability:             round4(invisRes.Noul),
		},
		NeedsHumanReview:  needsReview,
		DocumentTruncated: truncated,
		Diagnostics:       diag,
	}
	return out, rawProbs, http.StatusOK, nil
}

func (s *Server) callSystemOne(
	ctx context.Context,
	state string,
	images []string,
	questions map[string]systemOneQuestion,
) (systemOneResponse, error) {
	bodyBytes, err := marshalJSONNoEscape(systemOneRequest{
		Model:     s.cfg.Model,
		State:     state,
		Questions: questions,
		Images:    images,
	})
	if err != nil {
		return systemOneResponse{}, err
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, s.cfg.VLLMBaseURL+"/v1/systemone", bytes.NewReader(bodyBytes))
	if err != nil {
		return systemOneResponse{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := s.client.Do(httpReq)
	if err != nil {
		return systemOneResponse{}, errors.New("appel vLLM /v1/systemone échoué (moteur injoignable ou timeout)")
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return systemOneResponse{}, errors.New("lecture réponse vLLM échouée")
	}
	if resp.StatusCode != http.StatusOK {
		msg := strings.TrimSpace(string(respBody))
		if len(msg) > maxUpstreamErrorBytes {
			msg = trimUTF8Prefix(msg, maxUpstreamErrorBytes) + "..."
		}
		return systemOneResponse{}, fmt.Errorf("vLLM /v1/systemone HTTP %d: %s", resp.StatusCode, msg)
	}

	var parsed systemOneResponse
	if err := json.Unmarshal(respBody, &parsed); err != nil {
		return systemOneResponse{}, errors.New("décodage JSON vLLM échoué")
	}
	if len(parsed.Answers) == 0 {
		var flatAnswers map[string]systemOneAnswer
		if err := json.Unmarshal(respBody, &flatAnswers); err == nil && len(flatAnswers) > 0 {
			parsed.Answers = flatAnswers
		}
	}
	checkLabelMass(parsed.Diagnostics)
	return parsed, nil
}

func (s *Server) topKCandidates(probs map[string]float64, k int) []Candidate {
	type kv struct {
		code string
		prob float64
	}
	items := make([]kv, 0, len(probs))
	for code, p := range probs {
		items = append(items, kv{code: code, prob: p})
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].prob != items[j].prob {
			return items[i].prob > items[j].prob
		}
		return items[i].code < items[j].code
	})
	if len(items) > k {
		items = items[:k]
	}
	out := make([]Candidate, 0, len(items))
	for _, it := range items {
		cc := s.typeToClass[it.code]
		ce := s.matrix.ClassCodes[cc]
		te := ce.TypeCodes[it.code]
		out = append(out, Candidate{
			ClassCode:  cc,
			ClassLabel: ce.Label,
			TypeCode:   it.code,
			TypeLabel:  te.Label,
			Confidence: round4(it.prob),
		})
	}
	return out
}

func normalizeImages(raw []string) ([]string, error) {
	if len(raw) == 0 {
		return nil, nil
	}
	if len(raw) > maxClefImages {
		return nil, fmt.Errorf("Clef-2 accepte au maximum %d images par requête", maxClefImages)
	}
	out := make([]string, 0, len(raw))
	totalDecoded := 0
	for i, item := range raw {
		s := strings.TrimSpace(item)
		if s == "" {
			return nil, fmt.Errorf("images_base64[%d] vide", i)
		}
		lower := strings.ToLower(s)
		if strings.HasPrefix(lower, "http://") || strings.HasPrefix(lower, "https://") || strings.HasPrefix(lower, "file://") {
			return nil, fmt.Errorf("images_base64[%d] : URLs interdites", i)
		}
		var declaredMIME, b64Payload string
		if strings.HasPrefix(lower, "data:") {
			comma := strings.IndexByte(s, ',')
			if comma < 0 {
				return nil, fmt.Errorf("images_base64[%d] : Data URL malformée", i)
			}
			header := strings.ToLower(s[5:comma])
			if !strings.HasSuffix(header, ";base64") {
				return nil, fmt.Errorf("images_base64[%d] : encodage ;base64 requis", i)
			}
			declaredMIME = strings.TrimSuffix(header, ";base64")
			b64Payload = s[comma+1:]
		} else {
			b64Payload = s
		}
		b64Clean := strings.Map(func(r rune) rune {
			if r == '\r' || r == '\n' || r == ' ' || r == '\t' {
				return -1
			}
			return r
		}, b64Payload)
		decoded, err := base64.StdEncoding.DecodeString(b64Clean)
		if err != nil {
			decoded, err = base64.RawStdEncoding.DecodeString(b64Clean)
			if err != nil {
				return nil, fmt.Errorf("images_base64[%d] : base64 invalide", i)
			}
		}
		totalDecoded += len(decoded)
		if totalDecoded > maxDecodedImagesBytes {
			return nil, errors.New("taille cumulée des images décodées > 16 MiB")
		}
		detectedMIME := detectImageMIME(decoded)
		if detectedMIME == "" {
			return nil, fmt.Errorf("images_base64[%d] : format non supporté (PNG/JPEG/WebP uniquement)", i)
		}
		if declaredMIME != "" && declaredMIME != detectedMIME && !(declaredMIME == "image/jpg" && detectedMIME == "image/jpeg") {
			return nil, fmt.Errorf("images_base64[%d] : MIME incohérent", i)
		}
		out = append(out, "data:"+detectedMIME+";base64,"+base64.StdEncoding.EncodeToString(decoded))
	}
	return out, nil
}

func detectImageMIME(b []byte) string {
	if len(b) >= 8 && b[0] == 0x89 && b[1] == 0x50 && b[2] == 0x4E && b[3] == 0x47 &&
		b[4] == 0x0D && b[5] == 0x0A && b[6] == 0x1A && b[7] == 0x0A {
		return "image/png"
	}
	if len(b) >= 3 && b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF {
		return "image/jpeg"
	}
	if len(b) >= 12 && string(b[0:4]) == "RIFF" && string(b[8:12]) == "WEBP" {
		return "image/webp"
	}
	return ""
}

func checkLabelMass(diag map[string]any) {
	if diag == nil {
		return
	}
	if lm, ok := diag["label_mass"].(float64); ok && lm < 0.90 {
		log.Printf("ATTENTION: label_mass racine anormalement bas (%.4f)", lm)
	}
	for qid, val := range diag {
		if m, ok := val.(map[string]any); ok {
			if lm, ok := m["label_mass"].(float64); ok && lm < 0.90 {
				log.Printf("ATTENTION: label_mass[%s] anormalement bas (%.4f)", qid, lm)
			}
		}
	}
}

func marginTop2(probs map[string]float64) float64 {
	if len(probs) == 0 {
		return 0
	}
	top1, top2 := -1.0, -1.0
	for _, p := range probs {
		if p > top1 {
			top2 = top1
			top1 = p
		} else if p > top2 {
			top2 = p
		}
	}
	if top2 < 0 {
		return round4(top1)
	}
	return round4(top1 - top2)
}

func foldText(s string) string {
	r := strings.NewReplacer(
		"é", "e", "è", "e", "ê", "e", "ë", "e",
		"à", "a", "â", "a", "ä", "a",
		"î", "i", "ï", "i",
		"ô", "o", "ö", "o",
		"ù", "u", "û", "u", "ü", "u",
		"ç", "c", "œ", "oe", "æ", "ae",
		"’", "'",
	)
	return r.Replace(strings.ToLower(strings.TrimSpace(s)))
}

func truncateHeadTail(s string, maxBytes int) (string, bool) {
	if maxBytes <= 0 || len(s) <= maxBytes {
		return s, false
	}
	avail := maxBytes - len(truncationSeparator)
	if avail <= 0 {
		return trimUTF8Prefix(s, maxBytes), true
	}
	headLen := int(float64(avail) * 0.65)
	tailLen := avail - headLen
	return trimUTF8Prefix(s, headLen) + truncationSeparator + trimUTF8Suffix(s, tailLen), true
}

func trimUTF8Prefix(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if maxBytes >= len(s) {
		return s
	}
	for maxBytes > 0 && !utf8.RuneStart(s[maxBytes]) {
		maxBytes--
	}
	return s[:maxBytes]
}

func trimUTF8Suffix(s string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if maxBytes >= len(s) {
		return s
	}
	start := len(s) - maxBytes
	for start < len(s) && !utf8.RuneStart(s[start]) {
		start++
	}
	return s[start:]
}

func topKMap(m map[string]float64, k int) map[string]float64 {
	if k <= 0 || len(m) <= k {
		return roundMap4(m)
	}
	type kv struct {
		key string
		val float64
	}
	items := make([]kv, 0, len(m))
	for key, val := range m {
		items = append(items, kv{key, val})
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].val != items[j].val {
			return items[i].val > items[j].val
		}
		return items[i].key < items[j].key
	})
	out := make(map[string]float64, k)
	for i := 0; i < k; i++ {
		out[items[i].key] = round4(items[i].val)
	}
	return out
}

func roundMap4(m map[string]float64) map[string]float64 {
	out := make(map[string]float64, len(m))
	for k, v := range m {
		out[k] = round4(v)
	}
	return out
}

func marshalJSONNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	data, err := marshalJSONNoEscape(v)
	if err != nil {
		http.Error(w, `{"error":"erreur sérialisation JSON"}`, http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write(data)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

func envStr(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func envInt(key string, def int) int {
	if v := os.Getenv(key); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func envFloat(key string, def float64) float64 {
	if v := os.Getenv(key); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			return f
		}
	}
	return def
}
EOF

log "Compilation statique de ${INSTALL_DIR}/dmp-classifier (CGO_ENABLED=0, ${GO_ARCH})..."
(
  cd "${BUILD_DIR}"
  [[ -n "${CUSTOM_GOROOT}" ]] && export GOROOT="${CUSTOM_GOROOT}"
  export GOPATH="${BUILD_DIR}/gopath"
  export GOCACHE="${BUILD_DIR}/gocache"
  export GOTOOLCHAIN=local
  "${GO_BIN}" mod init dmp-classifier >/dev/null 2>&1
  CGO_ENABLED=0 GOOS=linux GOARCH="${GO_ARCH}" \
    "${GO_BIN}" build -trimpath -ldflags="-s -w" -o "${INSTALL_DIR}/dmp-classifier.tmp" main.go
)
install -m 0755 "${INSTALL_DIR}/dmp-classifier.tmp" "${INSTALL_DIR}/dmp-classifier"
rm -f "${INSTALL_DIR}/dmp-classifier.tmp"

# --- 7. Service systemd durci pour le proxy Go (REST + MCP) -------------------
if [[ -n "${AUTH_TOKEN}" ]]; then
  umask 0077
  printf 'AUTH_TOKEN=%s\n' "${AUTH_TOKEN}" > "${CONFIG_DIR}/auth.env"
  chmod 0600 "${CONFIG_DIR}/auth.env"
fi

PROXY_HOST="${LISTEN_ADDR%:*}"
PROXY_HOST="${PROXY_HOST#[}"
PROXY_HOST="${PROXY_HOST%]}"
PROXY_NET_SANDBOX=""
if is_loopback_host "${PROXY_HOST}" && is_loopback_host "${VLLM_HOST}"; then
  PROXY_NET_SANDBOX=$'IPAddressDeny=any\nIPAddressAllow=localhost'
fi

log "Installation du service systemd durci dmp-classifier..."
cat <<EOF > /etc/systemd/system/dmp-classifier.service
[Unit]
Description=DMP XDS Classifier & MCP Server (Go static proxy -> vLLM Clef-2)
After=network-online.target dmp-clef2-vllm.service
Wants=dmp-clef2-vllm.service

[Service]
Type=simple
DynamicUser=yes
ExecStart=${INSTALL_DIR}/dmp-classifier
EnvironmentFile=-${CONFIG_DIR}/auth.env
Environment="LISTEN_ADDR=${LISTEN_ADDR}"
Environment="VLLM_BASE_URL=http://${VLLM_HOST}:${VLLM_PORT}"
Environment="CLEF_MODEL=clef-2"
Environment="CLASSIFY_MODE=${CLASSIFY_MODE}"
Environment="CONFIDENCE_THRESHOLD=${CONFIDENCE_THRESHOLD}"
Environment="MARGIN_THRESHOLD=${MARGIN_THRESHOLD}"
Environment="MATRIX_PATH=${INSTALL_DIR}/dmp_matrix.json"
Environment="MAX_STATE_BYTES=${MAX_STATE_BYTES}"
Environment="NO_PROXY=127.0.0.1,localhost,::1"
Environment="no_proxy=127.0.0.1,localhost,::1"
UMask=0077

# Durcissement maximaliste (binaire Go pur)
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
PrivateTmp=yes
PrivateDevices=yes
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
LockPersonality=yes
MemoryDenyWriteExecute=yes
CapabilityBoundingSet=
ReadOnlyPaths=${INSTALL_DIR}
RestrictAddressFamilies=AF_INET AF_INET6
${PROXY_NET_SANDBOX}
MemoryMax=512M

Restart=on-failure
RestartSec=2

[Install]
WantedBy=multi-user.target
EOF

# --- 8. Démarrage & tests de bout en bout (REST + MCP, données fictives) ------
systemctl daemon-reload
systemctl enable dmp-clef2-vllm dmp-classifier >/dev/null 2>&1
systemctl restart dmp-clef2-vllm

log "Attente du chargement de ${MODEL_ID} dans vLLM (jusqu'à 10 min au 1er boot SM121)..."
for i in $(seq 1 300); do
  if curl --noproxy '*' -fsS --max-time 2 "http://${VLLM_HOST}:${VLLM_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  if ! systemctl is-active --quiet dmp-clef2-vllm; then
    journalctl -u dmp-clef2-vllm -n 60 --no-pager >&2 || true
    die "dmp-clef2-vllm s'est arrêté pendant le chargement."
  fi
  if (( i % 10 == 0 )); then
    log "  toujours en chargement (${i}x2s)..."
  fi
  [[ "$i" -eq 300 ]] && die "Timeout vLLM après 600 s (voir : journalctl -u dmp-clef2-vllm -f)."
  sleep 2
done

systemctl restart dmp-classifier
for i in $(seq 1 30); do
  if curl --noproxy '*' -fsS --max-time 2 "http://${LISTEN_ADDR}/readyz" >/dev/null 2>&1; then
    break
  fi
  [[ "$i" -eq 30 ]] && {
    journalctl -u dmp-classifier -n 40 --no-pager >&2 || true
    die "dmp-classifier non prêt sur http://${LISTEN_ADDR}/readyz."
  }
  sleep 0.5
done

AUTH_CURL_ARGS=()
if [[ -n "${AUTH_TOKEN}" ]]; then
  AUTH_CURL_ARGS=(-H "Authorization: Bearer ${AUTH_TOKEN}")
fi

pretty() {
  if command -v jq >/dev/null 2>&1; then jq .; else cat; fi
}

log "Statistiques de la matrice ANS chargée :"
curl --noproxy '*' -fsS "http://${LISTEN_ADDR}/matrix/stats" | pretty

log "Test 1/4 — REST /classify (mode=${CLASSIFY_MODE}, RCP fictive) :"
curl --noproxy '*' -fsS --max-time 120 "${AUTH_CURL_ARGS[@]}" \
  -H "Content-Type: application/json" \
  --data-binary @- "http://${LISTEN_ADDR}/classify" <<'EOF' | pretty
{"document_text":"Réunion de Concertation Pluridisciplinaire (RCP) Hématologie (document fictif). Suivi pour syndrome myélodysplasique. Décision collégiale : initiation d'azacitidine en hôpital de jour et contrôle myélogramme à 4 cycles."}
EOF

log "Test 2/4 — MCP initialize + tools/list :"
curl --noproxy '*' -fsS "${AUTH_CURL_ARGS[@]}" \
  -H "Content-Type: application/json" \
  --data-binary @- "http://${LISTEN_ADDR}/mcp" <<'EOF' | pretty
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"install-smoke","version":"1.0"}}}
EOF

log "Test 3/4 — MCP lookup_dmp_code (0 ms GPU) :"
curl --noproxy '*' -fsS "${AUTH_CURL_ARGS[@]}" \
  -H "Content-Type: application/json" \
  --data-binary @- "http://${LISTEN_ADDR}/mcp" <<'EOF' | pretty
{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"lookup_dmp_code","arguments":{"query":"concertation"}}}
EOF

log "Test 4/4 — MCP classify_dmp_document (Markdown + tableau + image base64) :"
curl --noproxy '*' -fsS --max-time 120 "${AUTH_CURL_ARGS[@]}" \
  -H "Content-Type: application/json" \
  --data-binary @- "http://${LISTEN_ADDR}/mcp" <<'EOF' | pretty
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"classify_dmp_document","arguments":{"markdown":"# Compte rendu d'analyses biologiques\n\n![logo](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB)\n\n| Paramètre | Résultat | Norme |\n|---|---|---|\n| Hémoglobine | 13.4 g/dL | 13.0 - 17.0 |\n| Créatinine | 74 µmol/L | 62 - 106 |\n| CRP | < 5 mg/L | < 5 |","include_candidates":true}}}
EOF

echo ""
log "Installation complète validée."
log "  Santé / Prêt : http://${LISTEN_ADDR}/healthz | /readyz"
log "  REST XDS DMP : http://${LISTEN_ADDR}/classify"
log "  MCP HTTP     : http://${LISTEN_ADDR}/mcp (outils: classify_dmp_document, lookup_dmp_code)"
log "  Matrice ANS  : ${INSTALL_DIR}/dmp_matrix.json"
log "  Config vLLM  : ${CONFIG_DIR}/vllm.env (offline + IPAddressDeny=any)"
