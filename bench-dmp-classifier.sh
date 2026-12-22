#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

# ==============================================================================
# Benchmark minimaliste dmp-classifier (Clef-2 / DGX Spark)
# Mesure : p50, p95, max, débit séquentiel & parallèle (docs/s)
# Compare : mode hierarchical (2 passes) vs mode flat (1 passe, 108 codes)
# ==============================================================================

BASE_URL="${BASE_URL:-http://127.0.0.1:8080}"
ENDPOINT="${BASE_URL%/}/classify"
RUNS="${RUNS:-3}"                # Nb de passages sur le corpus (latence séquentielle)
CONCURRENCY="${CONCURRENCY:-4}"  # Nb de requêtes parallèles (= --max-num-seqs)
PAR_REPEATS="${PAR_REPEATS:-4}"  # Multiplicateur de corpus pour le test débit parallèle
INPUT_JSONL="${1:-}"             # Optionnel : fichier JSONL {"id":"...","document_text":"..."}

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

die() { printf '[ERREUR] %s\n' "$*" >&2; exit 1; }

command -v curl >/dev/null 2>&1 || die "curl introuvable."
command -v python3 >/dev/null 2>&1 || die "python3 introuvable."

# 1. Vérification disponibilité du proxy et de vLLM
curl --noproxy '*' -fsS --max-time 5 "${BASE_URL%/}/readyz" >/dev/null \
  || die "Service non prêt sur ${BASE_URL%/}/readyz."

# 2. Préparation du corpus (fourni en argument ou 6 documents fictifs intégrés)
CORPUS="${TMP_DIR}/corpus.jsonl"
if [[ -n "${INPUT_JSONL}" ]]; then
  [[ -f "${INPUT_JSONL}" ]] || die "Fichier introuvable : ${INPUT_JSONL}"
  cp "${INPUT_JSONL}" "${CORPUS}"
else
  cat <<'EOF' > "${CORPUS}"
{"id":"rcp_hemato","document_text":"Réunion de Concertation Pluridisciplinaire (RCP) Hématologie du 18/12/2026. Patient suivi pour syndrome myélodysplasique. Décision collégiale : initiation d'azacitidine en hôpital de jour et contrôle myélogramme à 4 cycles."}
{"id":"crh_sortie","document_text":"Lettre de liaison à la sortie d'hospitalisation du 15/12/2026. Service de Médecine Interne. Motif : décompensation cardiaque globale. Évolution favorable sous diurétiques IV relayés per os. Ordonnance de sortie remise et consultation cardiologique prévue à J30."}
{"id":"ordonnance","document_text":"Ordonnance médicale du 20/12/2026. Amoxicilline 1g : 1 comprimé matin, midi et soir pendant 6 jours. Paracétamol 1g en cas de fièvre ou douleur, maximum 3g/24h. Non renouvelable."}
{"id":"biologie","document_text":"Laboratoire de Biologie Médicale - Compte rendu d'analyses du 19/12/2026. NFS : Hémoglobine 13.4 g/dL, Leucocytes 6.8 G/L, Plaquettes 245 G/L. Ionogramme sanguin : Na 140 mmol/L, K 4.1 mmol/L, Créatinine 74 µmol/L, DFG CKD-EPI 92 mL/min. CRP < 5 mg/L."}
{"id":"imagerie_irm","document_text":"Service de Radiologie - Compte rendu d'IRM cérébrale du 17/12/2026. Indication : céphalées inhabituelles. Technique : séquences T1, T2, FLAIR, diffusion et TOF. Résultat : absence de lésion ischémique récente, pas de processus expansif intracrânien, système ventriculaire symétrique. Conclusion : IRM cérébrale normale."}
{"id":"anapath_sens","document_text":"Laboratoire d'Anatomie et Cytologie Pathologiques - Biopsie hépatique du 21/12/2026. Examen histologique : prolifération adénocarcinomateuse moyennement différenciée compatible avec une métastase d'origine digestive (CK20+, CDX2+, CK7-). Résultat transmis en priorité au clinicien prescripteur avant annonce diagnostique au patient."}
EOF
fi

# Génération des payloads JSON propres par mode (immunisé contre les guillemets/retours ligne)
DOC_COUNT="$(
python3 - "${CORPUS}" "${TMP_DIR}" <<'PY'
import json, pathlib, sys

corpus = pathlib.Path(sys.argv[1])
tmp = pathlib.Path(sys.argv[2])
docs = []

with corpus.open(encoding="utf-8") as f:
    for idx, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        doc_id = str(obj.get("id") or f"doc_{idx:03d}")
        text = obj.get("document_text") or obj.get("text") or ""
        if not text.strip():
            continue
        docs.append((idx - 1, doc_id, text))

if not docs:
    raise SystemExit("Corpus vide.")

(tmp / "index.json").write_text(
    json.dumps([{"idx": i, "id": d} for i, d, _ in docs], ensure_ascii=False),
    encoding="utf-8",
)

for mode in ("hierarchical", "flat"):
    for i, _, text in docs:
        payload = {"mode": mode, "document_text": text}
        (tmp / f"req_{mode}_{i}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )

print(len(docs))
PY
)"

printf 'Endpoint : %s | Corpus : %d docs | Runs séq : %d | Concurrence : %d\n' \
  "${ENDPOINT}" "${DOC_COUNT}" "${RUNS}" "${CONCURRENCY}"

# 3. Warmup (1 requête par mode pour chauffer le page cache Engram)
printf 'Warmup...'
for mode in hierarchical flat; do
  curl --noproxy '*' -sS --max-time 120 -o /dev/null \
    -H "Content-Type: application/json" \
    --data-binary "@${TMP_DIR}/req_${mode}_0.json" \
    "${ENDPOINT}" || true
done
printf ' OK\n'

# 4. Latence séquentielle (p50 / p95 / max) + capture des scores par document
for mode in hierarchical flat; do
  tsv="${TMP_DIR}/seq_${mode}.tsv"
  : > "${tsv}"
  t0="$(date +%s.%N)"
  for ((r = 1; r <= RUNS; r++)); do
    for ((i = 0; i < DOC_COUNT; i++)); do
      out_json="${TMP_DIR}/resp_${mode}_${i}.json"
      # On conserve la réponse complète au 1er passage pour le tableau comparatif
      target_out="/dev/null"
      [[ "${r}" -eq 1 ]] && target_out="${out_json}"

      meta="$(curl --noproxy '*' -sS --max-time 120 \
        -o "${target_out}" \
        -w "%{http_code}\t%{time_total}" \
        -H "Content-Type: application/json" \
        --data-binary "@${TMP_DIR}/req_${mode}_${i}.json" \
        "${ENDPOINT}" || printf '000\t0')"
      printf '%d\t%d\t%s\n' "${r}" "${i}" "${meta}" >> "${tsv}"
    done
  done
  t1="$(date +%s.%N)"
  printf '%s\t%s\n' "${t0}" "${t1}" > "${TMP_DIR}/seq_wall_${mode}.txt"
done

# 5. Débit parallèle (xargs -P CONCURRENCY + curl)
cat <<'EOF' > "${TMP_DIR}/worker.sh"
#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
req_file="$1"
endpoint="$2"
err_file="$3"
code="$(curl --noproxy '*' -sS --max-time 120 -o /dev/null -w "%{http_code}" \
  -H "Content-Type: application/json" \
  --data-binary "@${req_file}" \
  "${endpoint}" || printf '000')"
if [[ "${code}" != "200" ]]; then
  printf '%s\n' "${code}" >> "${err_file}"
fi
EOF
chmod +x "${TMP_DIR}/worker.sh"

for mode in hierarchical flat; do
  job_list="${TMP_DIR}/jobs_${mode}.txt"
  err_file="${TMP_DIR}/par_err_${mode}.txt"
  : > "${job_list}"
  : > "${err_file}"
  for ((r = 1; r <= PAR_REPEATS; r++)); do
    for ((i = 0; i < DOC_COUNT; i++)); do
      printf '%s/req_%s_%d.json\n' "${TMP_DIR}" "${mode}" "${i}" >> "${job_list}"
    done
  done
  total_jobs="$(( DOC_COUNT * PAR_REPEATS ))"
  t0="$(date +%s.%N)"
  xargs -P "${CONCURRENCY}" -I{} "${TMP_DIR}/worker.sh" "{}" "${ENDPOINT}" "${err_file}" < "${job_list}"
  t1="$(date +%s.%N)"
  printf '%s\t%s\t%d\n' "${t0}" "${t1}" "${total_jobs}" > "${TMP_DIR}/par_wall_${mode}.txt"
done

# 6. Agrégation des métriques et tableau comparatif des scores
python3 - "${TMP_DIR}" "${CONCURRENCY}" <<'PY'
import json, math, pathlib, sys

tmp = pathlib.Path(sys.argv[1])
conc = int(sys.argv[2])
docs = json.loads((tmp / "index.json").read_text(encoding="utf-8"))

def percentile(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)

print("\n=== PERFORMANCES (DGX Spark / Clef-2) ===")
hdr = f"{'Mode':<13} {'Req':>4} {'Err':>4} {'p50(ms)':>9} {'p95(ms)':>9} {'max(ms)':>9} {'Séq(d/s)':>10} {'//' + str(conc) + '(d/s)':>10}"
print(hdr)
print("-" * len(hdr))

for mode in ("hierarchical", "flat"):
    times_ms = []
    seq_err = 0
    for line in (tmp / f"seq_{mode}.tsv").read_text(encoding="utf-8").splitlines():
        _, _, code, sec = line.split("\t")
        if code == "200":
            times_ms.append(float(sec) * 1000.0)
        else:
            seq_err += 1
    times_ms.sort()

    t0, t1 = map(float, (tmp / f"seq_wall_{mode}.txt").read_text().split("\t"))
    seq_tps = len(times_ms) / max(t1 - t0, 1e-9)

    p0, p1, total_jobs = (tmp / f"par_wall_{mode}.txt").read_text().split("\t")
    par_err = len((tmp / f"par_err_{mode}.txt").read_text().splitlines())
    par_ok = int(total_jobs) - par_err
    par_tps = par_ok / max(float(p1) - float(p0), 1e-9)

    p50 = percentile(times_ms, 50)
    p95 = percentile(times_ms, 95)
    mx = times_ms[-1] if times_ms else float("nan")
    print(f"{mode:<13} {len(times_ms)+seq_err:>4} {seq_err+par_err:>4} {p50:>9.1f} {p95:>9.1f} {mx:>9.1f} {seq_tps:>10.2f} {par_tps:>10.2f}")

print("\n=== COMPARAISON DES SCORES (hierarchical vs flat) ===")
chdr = f"{'Document':<14} {'Hier (cls/type @ conf)':<28} {'Flat (cls/type @ conf)':<28} {'Δconf':>7} {'Invis H/F':>11} {'Accord':>7}"
print(chdr)
print("-" * len(chdr))

same_cls = 0
same_type = 0
low_lm_warnings = []

def check_lm(doc_id, mode, diag):
    if not isinstance(diag, dict):
        return
    for k, v in diag.items():
        if k == "label_mass" and isinstance(v, (int, float)) and v < 0.90:
            low_lm_warnings.append(f"{doc_id}/{mode}: label_mass={v:.4f}")
        elif isinstance(v, dict) and isinstance(v.get("label_mass"), (int, float)) and v["label_mass"] < 0.90:
            low_lm_warnings.append(f"{doc_id}/{mode}[{k}]: label_mass={v['label_mass']:.4f}")

for item in docs:
    i = item["idx"]
    doc_id = item["id"][:14]
    rh = json.loads((tmp / f"resp_hierarchical_{i}.json").read_text(encoding="utf-8"))
    rf = json.loads((tmp / f"resp_flat_{i}.json").read_text(encoding="utf-8"))

    check_lm(doc_id, "hierarchical", rh.get("diagnostics"))
    check_lm(doc_id, "flat", rf.get("diagnostics"))

    hc, ht = rh["classCode"]["code"], rh["typeCode"]["code"]
    hconf = float(rh["typeCode"]["confidence"])
    fc, ft = rf["classCode"]["code"], rf["typeCode"]["code"]
    fconf = float(rf["typeCode"]["confidence"])

    hi = float(rh["confidentiality_flag"]["probability"])
    fi = float(rf["confidentiality_flag"]["probability"])

    if hc == fc:
        same_cls += 1
    if ht == ft:
        same_type += 1

    accord = "OK" if (hc == fc and ht == ft) else ("CLS" if hc == fc else "DIFF")
    h_str = f"{hc}/{ht} @ {hconf:.3f}"
    f_str = f"{fc}/{ft} @ {fconf:.3f}"
    inv_str = f"{hi:.2f}/{fi:.2f}"
    print(f"{doc_id:<14} {h_str:<28} {f_str:<28} {fconf - hconf:>+7.3f} {inv_str:>11} {accord:>7}")

n = len(docs)
print(f"\nAccord classCode : {same_cls}/{n} ({100.0*same_cls/n:.1f}%) | Accord typeCode : {same_type}/{n} ({100.0*same_type/n:.1f}%)")
if low_lm_warnings:
    print("WARN label_mass < 0.90 :", "; ".join(low_lm_warnings))
PY
