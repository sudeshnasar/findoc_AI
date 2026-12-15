# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 21:42:43 2026

@author: sudes
"""

##creating preprocessing folders to staore the data

from pathlib import Path

preprocessing_folders = [
    project / "data" / "processed" / "annual_reports",
    project / "data" / "processed" / "press_releases",
    project / "data" / "processed" / "xbrl_data"
]

for folder in preprocessing_folders:
    folder.mkdir(parents=True, exist_ok=True)
    print("Created:", folder)

import bs4
import pandas as pd
import numpy as np
import sklearn

##Cleaning the annual reports (10-K) 
#on one NVIDIA 2021 annual report

from pathlib import Path
from bs4 import BeautifulSoup
import re
import pandas as pd

# Locate the NVIDIA 2021 annual report
nvda_folder = project / "data" / "annual_reports" / "NVDA"

nvda_files = list(nvda_folder.glob("*2021*.html"))

print("Files found:", len(nvda_files))

# Select the first matching report
nvda_file = nvda_files[0]

print("Selected file:", nvda_file.name)

# Read the HTML
with open(nvda_file, "r", encoding="utf-8", errors="ignore") as file:
    html_content = file.read()

# Parse HTML
soup = BeautifulSoup(html_content, "html.parser")

print("HTML loaded successfully!")

##Remove unnecessary HTML elements ,scripts, styles and non-visible content
for element in soup(["script", "style", "noscript"]):
    element.decompose()

# Remove SEC inline XBRL header and hidden sections
for element in soup.find_all(
    lambda tag: tag.name and (
        "header" in tag.name.lower() or
        "hidden" in tag.name.lower()
    ) and (
        "ix" in tag.name.lower() or
        "xbrl" in tag.name.lower()
    )
):
    element.decompose()

# Extract visible text
visible_text = soup.get_text(separator="\n", strip=True)

# Normalize whitespace
lines = [
    re.sub(r"\s+", " ", line).strip()
    for line in visible_text.splitlines()
]

clean_text = "\n".join(line for line in lines if line)

print("Cleaning completed!")
print("Original HTML characters:", len(html_content))
print("Cleaned text characters:", len(clean_text))

##looking for important financial sections are present or not as it is important for futre pipeline
sections = [
    "Item 1. Business",
    "Risk Factors",
    "Management's Discussion and Analysis",
    "Financial Statements",
    "Revenue Recognition"
]

for section in sections:
    print(section, ":", section.lower() in clean_text.lower())
    
##cleaning strategy works for 1 company now cleaning the rest of the companys information

from bs4 import BeautifulSoup
import re
import pandas as pd

cleaned_records = []

for ticker in companies:

    folder = project / "data" / "annual_reports" / ticker
    html_files = list(folder.glob("*.html"))

    print(f"\nProcessing {ticker}: {len(html_files)} files")

    for file_path in html_files:

        try:
            # Read HTML
            with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                html_content = file.read()

            # Parse HTML
            soup = BeautifulSoup(html_content, "html.parser")

            # Remove unnecessary elements
            for element in soup(["script", "style", "noscript"]):
                element.decompose()

            # Remove inline XBRL header and hidden sections
            for element in soup.find_all(
                lambda tag: tag.name and
                ("header" in tag.name.lower() or
                 "hidden" in tag.name.lower()) and
                ("ix" in tag.name.lower() or
                 "xbrl" in tag.name.lower())
            ):
                element.decompose()

            # Extract text
            visible_text = soup.get_text(separator="\n", strip=True)

            # Normalize whitespace
            lines = [
                re.sub(r"\s+", " ", line).strip()
                for line in visible_text.splitlines()
            ]

            clean_text = "\n".join(line for line in lines if line)

            # Extract report year from filename
            year_match = re.search(r"202[1-4]", file_path.name)
            report_year = year_match.group(0) if year_match else None

            # Store result
            cleaned_records.append({
                "ticker": ticker,
                "report_year": report_year,
                "filename": file_path.name,
                "clean_text": clean_text,
                "text_length": len(clean_text)
            })

            print("Cleaned:", file_path.name)

        except Exception as e:
            print("Error:", file_path.name, e)


# Convert to DataFrame
cleaned_df = pd.DataFrame(cleaned_records)

# Save cleaned data
output_folder = project / "data" / "extracted_text"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "annual_reports_cleaned.csv"

cleaned_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\nCleaning completed!")
print("Total cleaned reports:", len(cleaned_df))
print("Saved to:", output_file)

