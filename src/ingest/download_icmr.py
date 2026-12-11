"""Download official ICMR Standard Treatment Workflows (STWs) and clinical guidelines."""

from __future__ import annotations

import json
import os
import re
import ssl
import urllib.request
from pathlib import Path
from typing import Dict, List

from bs4 import BeautifulSoup

ICMR_STW_PAGE = "https://www.icmr.gov.in/standard-treatment-workflows-stws"

# Core Volume compendiums + updated 2024-2026 specialty/condition STW PDFs
# (These cover all 4 official ICMR STW Volumes plus the latest updated STWs)
CURATED_CORE_URLS: List[str] = [
    # Official 4 STW Volumes
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1793170680_1725444938_stw_manual_v1_stw_i.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1733131854_icmr_stw_ptb_eptb.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1733131850_stw_vol_3_20222.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1733131852_stw_vol_4_2024.pdf",
    # Latest / Updated Specialty & Condition STWs (2024-2026)
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1733214641_endocrinology.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1742815718_tibialplateaufractures.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1765885318_maleinfertility2.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1771568637_obg_all-2.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1768800256_urology_all.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1778941063_hypertensioninadults_final.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1771492063_bradyarrthymia13_2_2.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1793170714_cardiologyall.pdf",
    "https://www.icmr.gov.in/icmrobject/uploads/STWs/1793170716_nephrology.pdf",
    # Official ICMR Clinical Guidelines (Antimicrobial Use, Diabetes, Diagnostics, CROs)
    "https://www.icmr.gov.in/icmrobject/custom_data/pdf/resource-guidelines/Treatment_Guidelines_2019_Final.pdf",
    "https://www.icmr.gov.in/icmrobject/custom_data/pdf/resource-guidelines/ICMR_GuidelinesType2diabetes2018_0.pdf",
    "https://www.icmr.gov.in/icmrobject/custom_data/pdf/resource-guidelines/ICMR_Guidelines_for_Management_of_Type_1_Diabetes.pdf",
    "https://www.icmr.gov.in/icmrobject/custom_data/pdf/resource-guidelines/Diagnosis_and_management_of_CROs.pdf",
    "https://www.icmr.gov.in/icmrobject/custom_data/pdf/resource-guidelines/NEDL_2019.pdf",
]


def _ssl_context() -> ssl.SSLContext:
    return ssl._create_unverified_context()


def scrape_stw_catalog(page_url: str = ICMR_STW_PAGE) -> List[Dict[str, str]]:
    """Scrape all official STW PDF links and metadata from the ICMR STWs page."""
    req = urllib.request.Request(page_url, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=30, context=_ssl_context()).read().decode("utf-8", "ignore")
    soup = BeautifulSoup(html, "html.parser")
    catalog: Dict[str, Dict[str, str]] = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if "uploads/STWs/" in href and href.lower().endswith(".pdf"):
            if href in catalog:
                continue
            row = a.find_parent(["tr", "li", "div"])
            label = " ".join(row.get_text(" ", strip=True).split()) if row else ""
            if row and len(label) < 20 and row.parent:
                label = " ".join(row.parent.get_text(" ", strip=True).split())
            catalog[href] = {
                "filename": href.split("/")[-1],
                "url": href,
                "label": label[:200],
            }
    return list(catalog.values())


def download_pdfs(urls: List[str], out_dir: Path, force: bool = False, retries: int = 3) -> List[Path]:
    """Download each PDF URL into out_dir with retries if not already present."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = _ssl_context()
    saved: List[Path] = []
    for url in urls:
        fname = url.split("/")[-1]
        dest = out_dir / fname
        if dest.exists() and dest.stat().st_size > 1000 and not force:
            print(f"[skip] {fname} ({dest.stat().st_size / 1024:.1f} KB)")
            saved.append(dest)
            continue
        for attempt in range(1, retries + 1):
            try:
                print(f"[download] (try {attempt}/{retries}) {url} -> {fname}")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                tmp = dest.with_suffix(".part")
                with urllib.request.urlopen(req, timeout=120, context=ctx) as resp, tmp.open("wb") as fh:
                    total = 0
                    while True:
                        chunk = resp.read(65536)
                        if not chunk:
                            break
                        fh.write(chunk)
                        total += len(chunk)
                tmp.replace(dest)
                print(f"   saved {total / 1024 / 1024:.2f} MB")
                saved.append(dest)
                break
            except Exception as exc:
                print(f"   attempt {attempt} failed: {exc}")
                if attempt == retries:
                    print(f"   [warn] skipping {fname} after {retries} failures")
    return saved


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    raw_dir = root / "data" / "raw_pdfs"
    meta_dir = root / "data" / "processed"
    meta_dir.mkdir(parents=True, exist_ok=True)

    catalog = scrape_stw_catalog()
    (meta_dir / "icmr_stw_catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"Cataloged {len(catalog)} official ICMR STW PDFs.")

    # Download core volumes + updated STWs
    download_pdfs(CURATED_CORE_URLS, raw_dir)


if __name__ == "__main__":
    main()
