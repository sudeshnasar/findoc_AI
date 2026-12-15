# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 14:25:00 2026

@author: sudes
"""

import requests
import pandas as pd
import time
from pathlib import Path

# SEC request identification
headers = {
    "User-Agent": "FinDocAI Student sudeshna.sar@gmail.com",
    "Accept-Encoding": "gzip, deflate"
}

##Fetching and identify selected 8 companies 10-K filings for financial reporting years 2021–2024. 

all_filings = []

for _, company in selected_df.iterrows():

    ticker = company["ticker"]
    cik = str(company["cik_str"]).zfill(10)

    print("Fetching:", ticker)

    url = f"https://data.sec.gov/submissions/CIK{cik}.json"

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    company_json = response.json()

    recent = company_json["filings"]["recent"]

    filings_df = pd.DataFrame(recent)

    # Select annual reports
    annual_reports = filings_df[
        filings_df["form"] == "10-K"
    ].copy()

    # Keep financial reporting years 2021–2024
    annual_reports = annual_reports[
        annual_reports["reportDate"].str[:4].isin(
            ["2021", "2022", "2023", "2024"]
        )
    ]

    annual_reports["ticker"] = ticker
    annual_reports["cik"] = cik

    all_filings.append(annual_reports)

    time.sleep(0.2)

# Combine all companies
annual_filings_df = pd.concat(
    all_filings,
    ignore_index=True
)

print("\nTotal annual reports found:", len(annual_filings_df))

print(
    annual_filings_df[
        ["ticker", "form", "filingDate", "reportDate", "primaryDocument"]
    ].sort_values(["ticker", "reportDate"])
)

##saving the filing reports to identify where they are coming from
metadata_folder = project / "data" / "metadata"
metadata_folder.mkdir(parents=True, exist_ok=True)

annual_filings_df.to_csv(
    metadata_folder / "SEC_10K_filing_metadata.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Filing metadata saved!")

##Now we download the original annual reports from the SEC archive.

import re

download_log = []

for _, filing in annual_filings_df.iterrows():

    ticker = filing["ticker"]
    cik = str(filing["cik"]).zfill(10)

    accession = filing["accessionNumber"]
    accession_folder = accession.replace("-", "")

    document_name = filing["primaryDocument"]

    # SEC archive uses the CIK without leading zeros
    cik_folder = str(int(cik))

    document_url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{cik_folder}/{accession_folder}/{document_name}"
    )

    report_year = str(filing["reportDate"])[:4]

    company_folder = (
        project / "data" / "annual_reports" / ticker
    )

    company_folder.mkdir(parents=True, exist_ok=True)

    filename = (
        f"{ticker}_10K_{report_year}_{accession_folder}.html"
    )

    output_path = company_folder / filename

    try:

        response = requests.get(
            document_url,
            headers=headers,
            timeout=60
        )

        response.raise_for_status()

        output_path.write_bytes(response.content)

        print("Downloaded:", filename)

        download_log.append({
            "ticker": ticker,
            "report_year": report_year,
            "filing_date": filing["filingDate"],
            "accession": accession,
            "document_url": document_url,
            "local_file": str(output_path),
            "status": "Downloaded"
        })

    except Exception as e:

        print("Download failed:", ticker, report_year, e)

        download_log.append({
            "ticker": ticker,
            "report_year": report_year,
            "accession": accession,
            "document_url": document_url,
            "local_file": str(output_path),
            "status": str(e)
        })

    time.sleep(0.2)

download_log_df = pd.DataFrame(download_log)

download_log_df.to_csv(
    metadata_folder / "SEC_10K_download_log.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDownload process completed!")
print(download_log_df["status"].value_counts())##downloaded html file

##checking the downloaded file if it contains data from 4 years or is there an empty file

for ticker in companies:
    folder = project / "data" / "annual_reports" / ticker
    html_files = list(folder.glob("*.html"))

    print(f"{ticker}: {len(html_files)} reports")

    for file in html_files:
        if file.stat().st_size == 0:
            print("  WARNING: Empty file:", file.name)

#converting html in clean text
from bs4 import BeautifulSoup
from pathlib import Path
import pandas as pd
import re
soup = BeautifulSoup(html_content, "html.parser")
##extracting text from 32 html reports
extracted_records = []

for ticker in companies:

    folder = project / "data" / "annual_reports" / ticker
    html_files = list(folder.glob("*.html"))

    print(f"\nProcessing {ticker}: {len(html_files)} files")

    for file_path in html_files:

        try:
            # Read HTML file
            with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                html_content = file.read()

            # Parse HTML using built-in parser
            soup = BeautifulSoup(html_content, "html.parser")

            # Remove unnecessary elements
            for element in soup(["script", "style", "noscript"]):
                element.decompose()

            # Extract headings (if available)
            headings = [
                h.get_text(" ", strip=True)
                for h in soup.find_all(["h1", "h2", "h3", "h4"])
            ]

            # Extract all readable text, including tables
            full_text = soup.get_text(separator="\n", strip=True)

            # Clean whitespace
            lines = [
                re.sub(r"\s+", " ", line).strip()
                for line in full_text.splitlines()
            ]

            clean_text = "\n".join(line for line in lines if line)

            # Extract reporting year
            year_match = re.search(r"_10K_(\d{4})_", file_path.name)
            report_year = year_match.group(1) if year_match else None

            extracted_records.append({
                "ticker": ticker,
                "report_year": report_year,
                "filename": file_path.name,
                "headings": " | ".join(headings),
                "full_text": clean_text,
                "text_length": len(clean_text)
            })

            print("Extracted:", file_path.name)

        except Exception as e:
            print("Error:", file_path.name, e)

print("\nText extraction completed!")
print("Total reports processed:", len(extracted_records))

##saving the extracted text
extracted_df = pd.DataFrame(extracted_records)

output_folder = project / "data" / "extracted_text"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "annual_reports_extracted_text.csv"

extracted_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("Saved:", output_file)
print("Total documents:", len(extracted_df))

##extracting tables

for tag in ["h1", "h2", "h3", "p", "table"]:
    print(tag, ":", len(soup.find_all(tag)))
for heading in soup.find_all(["h1", "h2", "h3"]):
    heading_text = heading.get_text(" ", strip=True)

    if "business" in heading_text.lower():
        print("Found heading:", heading_text)
        print(heading.parent.get_text(" ", strip=True)[:2000])
        break
for i, table in enumerate(soup.find_all("table")[:5]):

    print("\nTABLE NUMBER:", i + 1)

    table_text = table.get_text(" ", strip=True)

    print(table_text[:1500])
table_records = []

for i, table in enumerate(soup.find_all("table")):

    table_text = table.get_text(" ", strip=True)

    if table_text.strip():

        table_records.append({
            "table_number": i + 1,
            "table_text": table_text
        })

tables_df = pd.DataFrame(table_records)

print("Tables extracted:", len(tables_df))

display(tables_df.head())

##saving the dataframe 
extracted_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)
print("Total documents:", len(extracted_df))

print(extracted_df[["ticker", "report_year", "text_length"]])

print("\nFirst report text:")
print(extracted_df.iloc[0]["full_text"][:1000])

###### *k data collection for press_release/earning related documents

import requests
import pandas as pd

headers = {
    "User-Agent": "FinDocAI Student sudeshna.sarl@gmail.com",
    "Accept-Encoding": "gzip, deflate"
}

# NVIDIA CIK
cik = "0001045810"

# SEC submissions API
url = f"https://data.sec.gov/submissions/CIK{cik}.json"

response = requests.get(url, headers=headers, timeout=30)
response.raise_for_status()

nvidia_data = response.json()

# Extract filings
filings = nvidia_data["filings"]["recent"]

nvidia_8k_df = pd.DataFrame(filings)

# Select 8-K filings from 2021–2024
nvidia_8k_df = nvidia_8k_df[
    (nvidia_8k_df["form"] == "8-K") &
    (nvidia_8k_df["filingDate"].str[:4].astype(int).between(2021, 2024))
].copy()

# Select useful columns
nvidia_8k_df = nvidia_8k_df[
    ["filingDate", "reportDate", "accessionNumber",
     "primaryDocument", "primaryDocDescription"]
]

nvidia_8k_df = nvidia_8k_df.sort_values("filingDate")

print("NVIDIA 8-K filings found:", len(nvidia_8k_df))

display(nvidia_8k_df.head(20))

##exihibits attach to one filing for teh company NVDA
# Select the first NVIDIA 8-K filing
sample_filing = nvidia_8k_df.iloc[0]

# Remove dashes from accession number
accession = sample_filing["accessionNumber"].replace("-", "")

# SEC filing directory
cik_number = str(int(cik))

index_url = (
    f"https://www.sec.gov/Archives/edgar/data/"
    f"{cik_number}/{accession}/index.json"
)

index_response = requests.get(
    index_url,
    headers=headers,
    timeout=30
)

index_response.raise_for_status()

filing_index = index_response.json()

# List all documents attached to this filing
documents = filing_index["directory"]["item"]

exhibits_df = pd.DataFrame(documents)

display(exhibits_df[["name", "type", "size"]])

##downloading 2 htm file Quarterly earnings press release and CFO commentary

from pathlib import Path

# Create NVIDIA press release folder
output_folder = project / "data" / "press_releases" / "NVDA"
output_folder.mkdir(parents=True, exist_ok=True)

# SEC filing base URL
base_url = (
    f"https://www.sec.gov/Archives/edgar/data/"
    f"{cik_number}/{accession}/"
)

# Documents to download
files_to_download = [
    "q4fy21pr.htm",
    "q4fy21cfocommentary.htm"
]

for filename in files_to_download:

    file_url = base_url + filename

    response = requests.get(
        file_url,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    output_path = output_folder / filename

    with open(output_path, "wb") as file:
        file.write(response.content)

    print("Downloaded:", filename)

print("\nDownload completed!")

#now for the 8 company

# Keywords used to identify earnings-related documents
earnings_keywords = [
    "earnings",
    "quarterly results",
    "financial results",
    "quarter results",
    "quarter ended",
    "fourth quarter",
    "third quarter",
    "second quarter",
    "first quarter",
    "fiscal quarter",
    "press release",
    "cfo commentary",
    "financial highlights"
]


# Function to download SEC content
def sec_get(url):

    response = requests.get(
        url,
        headers=headers,
        timeout=30
    )

    response.raise_for_status()

    # Respect SEC rate limits
    time.sleep(0.12)

    return response


# Store information about downloaded documents
earnings_records = []

# Store any errors
errors = []


# Process all eight companies
for _, company in selected_df.iterrows():

    ticker = company["ticker"]
    cik = str(company["cik_str"]).zfill(10)

    print(f"\nProcessing {ticker}...")

    # Company output folder
    output_folder = (
        project / "data" / "press_releases" / ticker
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    try:

        # Get company submissions
        submissions_url = (
            f"https://data.sec.gov/submissions/CIK{cik}.json"
        )

        submissions = sec_get(submissions_url).json()

        filings = pd.DataFrame(
            submissions["filings"]["recent"]
        )

        # Select 8-K filings from 2021–2024
        filings = filings[
            (filings["form"] == "8-K") &
            (
                filings["filingDate"]
                .str[:4]
                .astype(int)
                .between(2021, 2024)
            )
        ].copy()

        print("8-K filings found:", len(filings))

        # Inspect every filing
        for _, filing in filings.iterrows():

            accession = filing["accessionNumber"]
            accession_clean = accession.replace("-", "")

            filing_date = filing["filingDate"]
            report_date = filing["reportDate"]

            # Complete SEC submission text
            filing_url = (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{int(cik)}/{accession_clean}/{accession}.txt"
            )

            try:

                filing_response = sec_get(filing_url)
                filing_text = filing_response.text

                # Extract individual document sections
                document_blocks = re.findall(
                    r"<DOCUMENT>(.*?)</DOCUMENT>",
                    filing_text,
                    flags=re.IGNORECASE | re.DOTALL
                )

                for block in document_blocks:

                    type_match = re.search(
                        r"<TYPE>\s*([^\r\n<]+)",
                        block,
                        flags=re.IGNORECASE
                    )

                    filename_match = re.search(
                        r"<FILENAME>\s*([^\r\n<]+)",
                        block,
                        flags=re.IGNORECASE
                    )

                    description_match = re.search(
                        r"<DESCRIPTION>\s*([^\r\n<]+)",
                        block,
                        flags=re.IGNORECASE
                    )

                    if not type_match or not filename_match:
                        continue

                    exhibit_type = type_match.group(1).strip()
                    filename = filename_match.group(1).strip()

                    description = (
                        description_match.group(1).strip()
                        if description_match
                        else ""
                    )

                    # Consider only financial-result exhibits
                    if not exhibit_type.upper().startswith("EX-99"):
                        continue

                    # Only HTML or PDF documents
                    if not filename.lower().endswith(
                        (".htm", ".html", ".pdf")
                    ):
                        continue

                    # Search description and document text
                    searchable_text = (
                        description + " " + block[:15000]
                    ).lower()

                    if not any(
                        keyword in searchable_text
                        for keyword in earnings_keywords
                    ):
                        continue

                    # SEC document URL
                    document_url = (
                        f"https://www.sec.gov/Archives/edgar/data/"
                        f"{int(cik)}/{accession_clean}/{filename}"
                    )

                    # Keep each document in its company folder
                    output_path = output_folder / (
                        f"{filing_date}_{accession_clean}_{filename}"
                    )

                    # Avoid downloading the same file again
                    if output_path.exists():

                        status = "Already exists"

                    else:

                        try:

                            document_response = sec_get(document_url)

                            with open(output_path, "wb") as file:
                                file.write(document_response.content)

                            status = "Downloaded"

                        except Exception as download_error:

                            status = "Download failed"

                            errors.append({
                                "ticker": ticker,
                                "filename": filename,
                                "error": str(download_error)
                            })

                    earnings_records.append({
                        "ticker": ticker,
                        "filing_date": filing_date,
                        "report_date": report_date,
                        "accession_number": accession,
                        "exhibit_type": exhibit_type,
                        "filename": filename,
                        "description": description,
                        "source_url": document_url,
                        "local_path": str(output_path),
                        "status": status
                    })

                    print(
                        f"{ticker}: {filename} - {status}"
                    )

            except Exception as filing_error:

                errors.append({
                    "ticker": ticker,
                    "filing_date": filing_date,
                    "error": str(filing_error)
                })

                print(
                    f"Error processing filing {accession}:",
                    filing_error
                )

    except Exception as company_error:

        errors.append({
            "ticker": ticker,
            "error": str(company_error)
        })

        print(
            f"Error processing company {ticker}:",
            company_error
        )


print("\nEarnings collection completed!")

##saving the metadata
earnings_df = pd.DataFrame(earnings_records)

metadata_folder = project / "data" / "metadata"
metadata_folder.mkdir(parents=True, exist_ok=True)

metadata_file = (
    metadata_folder / "earnings_releases_metadata.csv"
)

earnings_df.to_csv(
    metadata_file,
    index=False,
    encoding="utf-8-sig"
)

print("Metadata saved:", metadata_file)

##total documents collected

print("Total documents:", len(earnings_df))

print("\nDocuments by company:")
print(earnings_df.groupby("ticker").size())

print("\nDownload status:")
print(earnings_df["status"].value_counts())

print("\nDocuments by exhibit type:")
print(earnings_df["exhibit_type"].value_counts())

### Dataset 3, SEC Company Facts JSON

#extracting with only 1 company nvidia

import requests
import json
from pathlib import Path

# NVIDIA CIK
cik = "0001045810"

# SEC Company Facts API
url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

response = requests.get(
    url,
    headers=headers,
    timeout=30
)

response.raise_for_status()

nvidia_facts = response.json()

print("Company:", nvidia_facts["entityName"])

print("\nAvailable namespaces:")
print(nvidia_facts["facts"].keys())

print("\nNumber of US-GAAP financial concepts:")
print(len(nvidia_facts["facts"]["us-gaap"]))

#saving the file

# Create NVIDIA folder
output_folder = (
    project / "data" / "xbrl_data" / "NVDA"
)

output_folder.mkdir(parents=True, exist_ok=True)

# Save original JSON
output_file = output_folder / "NVDA_companyfacts.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(
        nvidia_facts,
        file,
        ensure_ascii=False,
        indent=2
    )

print("Saved:", output_file)
print("File size:", round(output_file.stat().st_size / 1024, 2), "KB")

#inspecting at NVIDIA's revenue data for better observation

revenue = nvidia_facts["facts"]["us-gaap"].get(
    "RevenueFromContractWithCustomerExcludingAssessedTax"
)

if revenue:
    print("Revenue concept:", revenue["label"])

    print("\nAvailable units:")
    print(revenue["units"].keys())

    for unit, records in revenue["units"].items():
        revenue_df = pd.DataFrame(records)

        revenue_df = revenue_df[
            revenue_df["fy"].between(2021, 2024)
        ]

        display(revenue_df.head(10))
else:
    print("Revenue concept not available under this tag.")
    
##downloading json files for all the 8 company

xbrl_download_log = []

for _, company in selected_df.iterrows():

    ticker = company["ticker"]
    cik = str(company["cik_str"]).zfill(10)

    print(f"\nDownloading {ticker}...")

    url = (
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    )

    output_folder = (
        project / "data" / "xbrl_data" / ticker
    )

    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = (
        output_folder / f"{ticker}_companyfacts.json"
    )

    try:
        if output_file.exists():
            print("Already downloaded:", ticker)
            status = "Already exists"

        else:
            response = requests.get(
                url,
                headers=headers,
                timeout=30
            )

            response.raise_for_status()

            company_facts = response.json()

            with open(output_file, "w", encoding="utf-8") as file:
                json.dump(
                    company_facts,
                    file,
                    ensure_ascii=False,
                    indent=2
                )

            print("Downloaded:", ticker)
            status = "Downloaded"

        xbrl_download_log.append({
            "ticker": ticker,
            "cik": cik,
            "filename": output_file.name,
            "status": status
        })

    except Exception as e:
        print("Error:", ticker, e)

        xbrl_download_log.append({
            "ticker": ticker,
            "cik": cik,
            "filename": output_file.name,
            "status": f"Error: {e}"
        })

    time.sleep(0.15)

xbrl_log_df = pd.DataFrame(xbrl_download_log)

display(xbrl_log_df)

