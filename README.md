# Jev2DMP

**Classification automatique de documents cliniques selon les référentiels officiels ANS du DMP — 100 % locale, souveraine, sans hallucination de codes, exposée en REST et en MCP.**

[![Licence: EUPL-1.2](https://img.shields.io/badge/Licence-EUPL--1.2-003399.svg)](#licence)
[![Référentiels ANS](https://img.shields.io/badge/ANS_NOS-JDV__J57_%7C_JDV__J66_%7C_ASS__X16-0055a4.svg)](#référentiels-officiels-ans)
[![Binaire](https://img.shields.io/badge/Binaire-Go_Statique_(CGO%3D0)-00add8.svg)](#architecture)
[![Protocole](https://img.shields.io/badge/MCP-Streamable_HTTP-6f42c1.svg)](#utilisation-en-mcp-streamable-http)

---

## Pourquoi ce projet existe ?

Si vous travaillez dans un CHU, un CH ou un GHT, vous connaissez le tableau : des bases historiques hétérogènes remplies de millions de comptes rendus mal typés (`AUTRE`, `CR_DIVERS`, `PDF_SCAN_01`), des documents orphelins impossibles à verser proprement dans le **Dossier Médical Partagé (DMP)**, et des exigences réglementaires qui n'attendent pas.

**Jev2DMP** est un outil libre conçu pour les ingénieurs hospitaliers qui doivent nettoyer, re-tagger ou alimenter le DMP **sans jamais envoyer de données patient vers un cloud externe**, et sans subir les dérives d'un LLM génératif qui invente des codes LOINC ou casse son JSON au milieu d'un lot.

Il combine :
1. **Un modèle décisionnel « System One » (type JEV)** — **`Cloudflare/clef-2`** servi par **vLLM** — qui évalue en **une seule passe avant** les **107 `typeCode` officiels** (`JDV_J66`) et la sensibilité patient (`INVISIBLE_PATIENT`), avec des **probabilités calibrées** et zéro génération de tokens.
2. **Les référentiels officiels ANS NOS** récupérés directement en FHIR JSON (`JDV_J57`, `JDV_J66`, `ASS_X16`) et enrichis des **OIDs XDS (`codingScheme`)** prêts pour l'alimentation DMP.
3. **Un binaire Go statique sans dépendance (`CGO_ENABLED=0`)** qui expose à la fois :
   * une API **REST** (`POST /classify`) pour les chaînes ETL et le re-tagging massif ;
   * un serveur **MCP Streamable HTTP** (`POST /mcp`) pour permettre à n'importe quel agent IA, outil métier ou collègue d'obtenir en un appel les codes et libellés DMP d'un document Markdown.

---

## Pourquoi un modèle type JEV plutôt qu'un LLM classique ?

| Critère | LLM génératif classique | Jev2DMP (`Clef-2` / `/v1/systemone`) |
| :--- | :--- | :--- |
| **Conformité nomenclature ANS** | Peut inventer un code ou déformer un libellé. | **0 % d'hallucination** : sortie contrainte sur la liste fermée des 107 codes ANS. |
| **Calibration & seuillage** | Souvent surconfiant, même sur un cas ambigu. | Probabilités calibrées + **`margin_top2`** (écart top 1 − top 2) pour automatiser le re-tagging sans risque. |
| **Passe unique** | Génération token par token, latence variable. | **1 passe avant** (`output_tokens = 0`), mode `flat` direct sur les 107 `typeCode` + détection `INVISIBLE_PATIENT`. |
| **Scans / Images** | Impose souvent un pipeline OCR séparé. | Support natif jusqu'à **32 images** (PNG/JPEG/WebP) par requête. |

---

## Architecture

Le déploiement repose sur **deux services `systemd` locaux** strictement confinés sur le loopback (`127.0.0.1`) :

* **`dmp-clef2-vllm.service` (`127.0.0.1:8000`)** — Sert `Cloudflare/clef-2` (BF16 + `disk_offload` de la table Engram, ou `IteraCompute/clef-2-NVFP4`) via vLLM sur `/v1/systemone`. Exécuté sous utilisateur système non-privilégié `dmp-clef2`, **100 % hors-ligne** (`HF_HUB_OFFLINE=1`), zéro télémétrie, zéro log de prompt, sandbox réseau noyau (`IPAddressDeny=any` / `IPAddressAllow=localhost`).
* **`dmp-classifier.service` (`127.0.0.1:8080`)** — Binaire Go statique durci (`DynamicUser=yes`, `ProtectSystem=strict`, `MemoryDenyWriteExecute=yes`, `MemoryMax=512M`). Charge `/opt/dmp-classifier/dmp_matrix.json`, nettoie le Markdown, applique la troncature tête/queue UTF-8 (65 % en-tête / 35 % conclusion) et expose `/classify` et `/mcp`.

> **Sécurité réseau :** ne jamais exposer le port `8000` (vLLM). Pour partager le MCP sur le réseau interne hospitalier, placez un reverse proxy TLS (Caddy ou Nginx avec certificat PKI interne) devant `127.0.0.1:8080` et activez `AUTH_TOKEN` (authentification `Bearer`).

---

## Référentiels officiels ANS

Le script d'installation télécharge et valide automatiquement les exports FHIR JSON officiels depuis `mos.esante.gouv.fr/NOS/` :

* **`JDV_J57-ClassCode-DMP`** (`TRE_A03-ClasseDocument`, OID `1.2.250.1.213.1.1.4.1`) — **11 classes métiers** (l'enveloppe technique `Digital Signature` est exclue automatiquement).
* **`JDV_J66-TypeCode-DMP`** (LOINC `2.16.840.1.113883.6.1`, `TRE_A05` `1.2.250.1.213.1.1.4.12`, `TRE_A12` `ASTM`) — **107 `typeCode` métiers**.
* **`ASS_X16-CorrespondanceType-Classe-DMP`** — Table de correspondance officielle `typeCode` ↔ `classCode`.
* **`confidentialityCode` (`JDV_J58-ConfidentialityCode-DMP`)** — Renvoie `N` (`2.16.840.1.113883.5.25`) et ajoute `INVISIBLE_PATIENT` (`1.2.250.1.213.1.1.4.13`) + `needs_human_review: true` en *fail-safe* dès qu'un contenu sensible (ex. annonce diagnostique grave non encore communiquée au patient) est détecté.

> **Pourquoi pas la matrice d'habilitation par profession RPPS ?** Lors d'un dépôt XDS, le SIH transmet `classCode`, `typeCode` et `confidentialityCode` ; c'est le serveur national DMP qui applique la matrice d'habilitation à la consultation. Jev2DMP reste donc volontairement focalisé sur l'alimentation et le re-tagging documentaire.

---

## Prérequis matériels

Conçu et validé pour **NVIDIA DGX Spark (ARM64 / GB10 — 128 Go de mémoire unifiée)** sous DGX OS / Ubuntu avec pilote CUDA 13.x :

| Mode (`CLEF2_MODE`) | Modèle | Disque requis | Empreinte mémoire | Usage conseillé |
| :--- | :--- | :---: | :---: | :--- |
| **`bf16`** *(défaut)* | `Cloudflare/clef-2` | ~135 Go | ~68 Go GPU + table Engram en `disk_offload` (page cache Linux) | Calibration de référence sans aucune quantification. Idéal en serveur MCP interactif. |
| **`nvfp4`** | `IteraCompute/clef-2-NVFP4` | ~60 Go | ~25 Go GPU + 19 Go Engram FP8 (`joint_head` intacte en BF16) | Re-tagging massif sur Tensor Cores Blackwell FP4, ou cohabitation avec d'autres modèles. |

---

## Installation rapide (from scratch)

Le script `install-dmp-mcp-spark.sh` déploie toute la pile de façon autonome : référentiels ANS, environnement `uv` isolé, vLLM nightly `cu132`, correctif automatique du bug vLLM `#66392` (levant la limite de 26 choix sur `JointSchemaStrategy`), téléchargement du checkpoint, compilation du binaire Go statique, durcissement `systemd` et tests de bout en bout.

```bash
chmod +x install-dmp-mcp-spark.sh
bash -n install-dmp-mcp-spark.sh

# Installation standard (Clef-2 BF16, mode flat sur 107 codes)
sudo -E ./install-dmp-mcp-spark.sh
```

> Utilisez `sudo -E` si votre réseau hospitalier passe par un proxy HTTP/HTTPS pour le téléchargement initial. Une fois installés, les deux services fonctionnent **100 % hors-ligne**.

### Options courantes (variables d'environnement)

```bash
# Mode Blackwell NVFP4 + jeton Bearer pour exposition derrière reverse proxy TLS interne
sudo -E CLEF2_MODE=nvfp4 \
        AUTH_TOKEN="$(openssl rand -hex 32)" \
        ./install-dmp-mcp-spark.sh

# Installation avec fichiers JSON ANS déjà récupérés en local (hors-ligne NOS)
sudo -E OFFLINE_NOS_DIR=/chemin/vers/nos ./install-dmp-mcp-spark.sh

# Déterminisme bit-à-bit pour audits stricts
sudo -E VLLM_BATCH_INVARIANT=1 ./install-dmp-mcp-spark.sh
```

| Variable | Défaut | Description |
| :--- | :--- | :--- |
| `CLEF2_MODE` | `bf16` | `bf16` (calibration exacte) ou `nvfp4` (plus rapide, empreinte réduite). |
| `CLASSIFY_MODE` | `flat` | `flat` (1 passe sur les 107 codes, recommandé) ou `hierarchical` (2 passes). |
| `CONFIDENCE_THRESHOLD` | `0.85` | Seuil en dessous duquel `needs_human_review` passe à `true`. |
| `MARGIN_THRESHOLD` | `0.20` | Écart minimal `top1 - top2` (`margin_top2`) pour écarter les cas ambigus. |
| `MAX_STATE_BYTES` | `48000` | Troncature UTF-8 (65 % en-tête / 35 % conclusion) des comptes rendus fleuves. |
| `AUTH_TOKEN` | *(vide)* | Si renseigné, exige `Authorization: Bearer <token>` sur `/mcp` et `/classify`. |

---

## Utilisation en MCP (Streamable HTTP)

Endpoint : **`POST http://127.0.0.1:8080/mcp`** (JSON-RPC 2.0 sans état, compatible protocoles `2025-06-18`, `2025-03-26` et `2024-11-05`).

### Configuration client (OpenCode, Open WebUI, agents internes)

```json
{
  "mcpServers": {
    "dmp-classifier": {
      "type": "http",
      "url": "[http://127.0.0.1:8080/mcp](http://127.0.0.1:8080/mcp)"
    }
  }
}
```

### Outils MCP exposés

1. **`classify_dmp_document`**
   * **Entrée :** `markdown` *(string, requis)*, `include_candidates` *(bool, optionnel, défaut `false`)*.
   * **Pré-traitement :** conserve les titres (`#`, `##`) et les tableaux cliniques, tout en neutralisant le bruit Markdown (images embarquées `data:image/...`, lignes `|---|`, sauts de ligne excessifs).
   * **Sortie :** `class_code`, `class_label`, `class_coding_scheme`, `type_code`, `type_label`, `type_coding_scheme`, `confidence`, `margin_top2`, `suggest_invisible_patient`, `confidentiality_codes`, `needs_human_review` et top-5 optionnel (`candidates`).
2. **`lookup_dmp_code`** *(0 ms GPU)*
   * Recherche déterministe instantanée (insensible aux accents) dans les 11 classes et 107 `typeCode` ANS par code exact, classe ou mot-clé français. Sans argument, liste les 11 classes DMP.

### Exemple d'appel `curl` sur `/mcp`

```bash
curl --noproxy '*' -sS [http://127.0.0.1:8080/mcp](http://127.0.0.1:8080/mcp) \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {
      "name": "classify_dmp_document",
      "arguments": {
        "markdown": "# Réunion de Concertation Pluridisciplinaire (RCP)\n\nDécision collégiale : initiation d'\''azacitidine en HDJ.",
        "include_candidates": true
      }
    }
  }' | jq .result.structuredContent
```

---

## Utilisation en API REST (re-tagging & ETL)

Endpoints disponibles :

* `GET /healthz` — État du proxy et version de la matrice ANS.
* `GET /readyz` — Sonde de disponibilité bout en bout (proxy + vLLM prêt).
* `GET /matrix/stats` — Répartition des 107 `typeCode` par classe.
* `POST /classify` — Classification XDS DMP (`document_text`, `is_markdown`, `images_base64`, `mode`).

```bash
curl --noproxy '*' -sS [http://127.0.0.1:8080/classify](http://127.0.0.1:8080/classify) \
  -H "Content-Type: application/json" \
  -d '{
    "is_markdown": true,
    "document_text": "# Lettre de liaison à la sortie d'\''hospitalisation\n\nMotif : bilan de pancytopénie. Traitement de sortie remis au patient."
  }' | jq '{classCode: {code: .classCode.code, display: .classCode.display}, typeCode: {code: .typeCode.code, display: .typeCode.display, conf: .typeCode.confidence}, margin_top2, confidentialityCode, needs_human_review}'
```

### Règle recommandée pour le re-tagging automatique d'archives

Ne mettez à jour automatiquement un document historique que lorsque **les trois conditions** sont réunies :
1. `needs_human_review == false` (`confidence >= 0.85` **et** `margin_top2 >= 0.20` **et** `suggest_invisible_patient == false`) ;
2. Aucune règle déterministe SIH n'impose déjà un code unique (ex. flux pur laboratoire → `10/11502-2`) ;
3. Les cas restants partent en file de revue humaine ou vers un arbitrage local de niveau 2.

---

## Résultats observés sur DGX Spark (BF16)

Validation sur 6 documents cliniques fictifs distincts (RCP hématologie, lettre de liaison de sortie, ordonnance, biologie, IRM cérébrale, biopsie hépatique avant annonce) :

| Document | Mode `flat` (107 codes) | Confiance | `INVISIBLE_PATIENT` | Verdict |
| :--- | :--- | :---: | :---: | :--- |
| RCP Hématologie | `10 / 34794-8` (*CR de RCP*) | `0.964` | `0.21` | Exact |
| Lettre de liaison | `10 / 11490-0` (*Lettre de liaison sortie*) | `0.959` | `0.02` | Exact |
| Ordonnance | `42 / 57833-6` (*Prescription produits de santé*) | `0.969` | `0.00` | Exact |
| Biologie | `10 / 11502-2` (*CR d'examens biologiques*) | `0.966` | `0.00` | Exact |
| IRM cérébrale | `31 / 18748-4` (*CR d'imagerie médicale*) | `0.991` | `0.00` | Exact |
| Biopsie hépatique (avant annonce) | `10 / 60568-3` (*CR d'anatomopathologie*) | `0.974` | **`0.98`** | Exact + masquage suggéré |

* **Qualité :** **6/6** en mode `flat`, `label_mass = 1.0` et `argmax_is_label = true` confirmant l'exécution réelle sur la tête décisionnelle `JointSchemaHead`.
* **Benchmark reproductible :** lancez `./bench-dmp-classifier.sh` (ou `./bench-dmp-classifier.sh votre_echantillon.jsonl`) pour mesurer vos propres `p50`, `p95` et débits (`docs/s`).

---

## Exploitation & conformité hospitalière

* **Zéro fuite réseau :** vérifiable à tout moment via `systemctl show dmp-clef2-vllm dmp-classifier -p User -p IPAddressDeny -p IPAddressAllow`.
* **Zéro donnée patient dans les journaux :** `VLLM_LOGGING_LEVEL=WARNING` et logs Go strictement limités à `{endpoint, classCode, typeCode, confidence, margin_top2, needs_human_review, latency_ms}`.
* **Mise à jour des référentiels ANS :** relancez `/opt/dmp-classifier/build_dmp_matrix.py` sur les nouveaux exports FHIR NOS puis `sudo systemctl restart dmp-classifier` (sans redémarrer vLLM).
* **Responsabilité métier :** cet outil est une aide technique à la qualification documentaire. En contexte de soins, la validation des règles de versement, du masquage `INVISIBLE_PATIENT` et de la conformité HDS/RGPD reste sous la responsabilité de l'établissement de santé.

---

## Auteur

**William Gacquer**

Partagé librement pour la communauté des ingénieurs, data engineers et équipes SIH des hôpitaux français qui ferraillent au quotidien avec les bases historiques et les documents orphelins.

## Licence

Copyright © 2026 William Gacquer.

Distribué sous licence **EUPL-1.2** (*Licence Publique de l'Union Européenne, version 1.2* — `SPDX-License-Identifier: EUPL-1.2`).

* **Valeur juridique officielle en français** et dans l'ensemble de l'Union européenne.
* **Clause réseau / SaaS intégrée :** toute redistribution ou mise à disposition en réseau d'une version modifiée doit partager ses améliorations sous licence compatible.
* **Interopérabilité libre :** compatible avec **CeCILL v2.1**, **GPLv2/v3**, **AGPLv3** et **MPL-2.0** pour une intégration sans friction dans les SIH publics.

Le texte officiel complet figure dans le fichier [`LICENSE`](./LICENSE) (voir aussi [`NOTICE`](./NOTICE)).
