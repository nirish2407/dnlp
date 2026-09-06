#!/bin/bash
# Download the PAWS-Wiki Labeled-Final splits from a commit-pinned mirror of
# the archived Google Research dataset. data/external/ is intentionally ignored.

set -uo pipefail
if [ ! -f multitask_classifier.py ]; then
  echo "ERROR: run this script from the repository root" >&2
  exit 1
fi

OUTDIR="data/external"
REVISION="dfa6cca8c6cf178ba296bf8bb95ce19e6c18040a"
BASE_URL="https://huggingface.co/datasets/sharad/paws-wiki/resolve/${REVISION}/labeled"
mkdir -p "${OUTDIR}"

download_split() {
  SOURCE_NAME="$1"
  TARGET_NAME="$2"
  EXPECTED_SHA256="$3"
  EXPECTED_LINES="$4"
  COMPATIBLE_SHA256="${5:-${EXPECTED_SHA256}}"
  TARGET="${OUTDIR}/${TARGET_NAME}"

  if [ -f "${TARGET}" ]; then
    ACTUAL_LINES=$(wc -l < "${TARGET}")
    HEADER=$(head -n 1 "${TARGET}")
    ACTUAL_SHA256=$(sha256sum "${TARGET}" | awk '{print $1}')
    if [ "${ACTUAL_LINES}" -eq "${EXPECTED_LINES}" ] \
       && [[ "${HEADER}" == *sentence1* ]] \
       && [[ "${HEADER}" == *sentence2* ]] \
       && [[ "${HEADER}" == *label* ]] \
       && { [ "${ACTUAL_SHA256}" = "${EXPECTED_SHA256}" ] \
            || [ "${ACTUAL_SHA256}" = "${COMPATIBLE_SHA256}" ]; }; then
      echo "keeping validated existing ${TARGET} (${ACTUAL_LINES} lines)"
      return 0
    fi
    echo "ERROR: existing ${TARGET} has an unexpected checksum, schema, or row count" >&2
    echo "Move it aside before re-running this script." >&2
    return 1
  fi

  TEMP_FILE=$(mktemp "${TARGET}.tmp.XXXXXX")
  curl -L --fail --retry 3 \
    -o "${TEMP_FILE}" \
    "${BASE_URL}/${SOURCE_NAME}?download=true"
  ACTUAL_SHA256=$(sha256sum "${TEMP_FILE}" | awk '{print $1}')
  ACTUAL_LINES=$(wc -l < "${TEMP_FILE}")
  if [ "${ACTUAL_SHA256}" != "${EXPECTED_SHA256}" ]; then
    echo "ERROR: checksum mismatch for ${SOURCE_NAME}" >&2
    exit 1
  fi
  if [ "${ACTUAL_LINES}" -ne "${EXPECTED_LINES}" ]; then
    echo "ERROR: expected ${EXPECTED_LINES} lines, got ${ACTUAL_LINES}" >&2
    exit 1
  fi
  mv "${TEMP_FILE}" "${TARGET}"
  echo "downloaded ${TARGET} (${ACTUAL_LINES} lines)"
}

download_split \
  train.csv paws_wiki_train.tsv \
  f8ac90c04483a5b4b2c3583aad5e355122702f6066dcdf18787051f2ac2e7c98 49402 \
  f8ac90c04483a5b4b2c3583aad5e355122702f6066dcdf18787051f2ac2e7c98
download_split \
  dev.csv paws_wiki_validation.tsv \
  069c5c604db421f5d3513e932e9b1025456f1ffa7321ddb8336189bbc627bd67 8001 \
  be488aec58121cd7b8ffe84bca7ce0919449054519fe1afa5dcd78b0f495eaca
download_split \
  test.csv paws_wiki_test.tsv \
  51fc5f45bf33e7991a0c09b38bb4ff1ee482afd170128ae5ae5d8c4ba1d250cf 8001 \
  26e7eddea0d5c8a3c6fbb63c681df302c5cdefd83e19c93d3409cdae86b6b199
