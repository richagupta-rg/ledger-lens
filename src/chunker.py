"""
chunker.py

YEH FILE KYA KARTI HAI:
Financial document (.txt) ko padhkar usse "chunks" mein todti hai — lekin dumb
fixed-size cutting nahi karti. Structure-aware chunking karti hai:
  1. Financial Table -> ek single chunk (kabhi nahi todte, rows related hote hain)
  2. Narrative paragraphs -> paragraph-boundary pe chunks (sentence beech mein nahi katega)

WHY THIS APPROACH (Phase 2 theory se):
  - Fixed-size chunking table ko todke numbers ko context se alag kar deti hai
    (jaise "Operating Margin" ek chunk mein, "18.8%" agle chunk mein chala jaaye)
  - Semantic/structure-aware chunking real financial documents ke liye zaroori hai
    kyunki tables aur narrative ka "meaning unit" alag hota hai
"""

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    """
    Ek chunk ka structure. Dataclass use kiya taaki har chunk ke saath
    uska METADATA bhi travel kare (sirf raw text nahi) -- yeh baad mein
    retrieval mein filtering/citation ke liye zaroori hoga.
    """
    chunk_id: str          # unique identifier, jaise "aravali_Q1_2024_table"
    company: str            # "Aravali Tech Ltd"
    quarter: str             # "Q1 2024"
    chunk_type: str           # "table" ya "narrative"
    section_name: str          # "Financial Highlights", "Management Discussion", etc.
    text: str                   # actual content
    source_file: str             # kis file se aaya, citation ke liye zaroori


def parse_document(filepath: str) -> list[Chunk]:
    """
    Ek financial report file ko padhke usse structured chunks mein todta hai.

    STEPS:
    1. File ko "=== SECTION X: NAME ===" markers se sections mein todo
    2. Har section ko identify karo -- yeh table hai ya narrative?
    3. Table ho to poora table ek chunk banao
    4. Narrative ho to paragraph-boundary pe multiple chunks banao
    """
    path = Path(filepath)
    raw_text = path.read_text()
    filename = path.name  # e.g. "aravali_tech_Q1_2024.txt"

    # Header se company aur quarter nikal rahe hain (pehli 2 lines mein hoti hain)
    lines = raw_text.strip().split("\n")
    company = lines[0].strip()          # "ARAVALI TECH LTD"
    quarter_line = [l for l in lines if l.startswith("Quarter:")][0]
    quarter = quarter_line.replace("Quarter:", "").split("(")[0].strip()  # "Q3 2024"

    # Regex se saare "=== SECTION N: NAME ===" markers dhoondo aur unse split karo
    # Yeh isliye kyunki humare documents mein consistent structure hai (jaisa real
    # filings mein bhi hota hai -- headers/sections predictable pattern follow karte hain)
    section_pattern = r"=== SECTION \d+: (.+?) ===\n"
    parts = re.split(section_pattern, raw_text)
    # re.split section markers ke beech content deta hai is order mein:
    # [preamble, section1_name, section1_content, section2_name, section2_content, ...]

    chunks: list[Chunk] = []
    chunk_counter = 0

    # parts[0] preamble hai (header info), parts[1] se pairs shuru hote hain
    for i in range(1, len(parts), 2):
        section_name = parts[i].strip()
        section_content = parts[i + 1].strip() if i + 1 < len(parts) else ""

        if "HIGHLIGHTS" in section_name.upper() or "TABLE" in section_content[:50].upper():
            # ============ TABLE HANDLING ============
            # Poora table ek single chunk banega -- kabhi nahi todenge
            # Kyu: "Operating Margin | 18.8%" -- yeh row apne aap mein incomplete
            # hai agar header row (Metric | Value) alag chunk mein chali jaaye
            chunk_counter += 1
            chunks.append(Chunk(
                chunk_id=f"{company.replace(' ', '_')}_{quarter.replace(' ', '_')}_table_{chunk_counter}",
                company=company,
                quarter=quarter,
                chunk_type="table",
                section_name=section_name,
                text=section_content,
                source_file=filename,
            ))
        else:
            # ============ NARRATIVE HANDLING ============
            # Paragraph-boundary pe todo -- double newline se paragraphs alag hote hain
            # Yeh "recursive character splitting" ka simple version hai (Phase 2):
            # pehle paragraph-level try karo, agar paragraph khud bahut bada hai
            # to sentence-level pe fallback karo
            paragraphs = [p.strip() for p in section_content.split("\n\n") if p.strip()]

            for para in paragraphs:
                # Agar paragraph chhota hai (<50 chars, jaise stray heading), skip karo
                if len(para) < 50:
                    continue
                chunk_counter += 1
                chunks.append(Chunk(
                    chunk_id=f"{company.replace(' ', '_')}_{quarter.replace(' ', '_')}_narrative_{chunk_counter}",
                    company=company,
                    quarter=quarter,
                    chunk_type="narrative",
                    section_name=section_name,
                    text=para,
                    source_file=filename,
                ))

    return chunks


def parse_all_documents(data_dir: str) -> list[Chunk]:
    """Data folder ke saare .txt files ko parse karke ek combined chunk-list deta hai."""
    all_chunks = []
    for filepath in sorted(Path(data_dir).glob("*.txt")):
        chunks = parse_document(str(filepath))
        all_chunks.extend(chunks)
    return all_chunks


if __name__ == "__main__":
    # QUICK TEST -- yeh chalao dekhne ke liye ki chunking sahi ho rahi hai
    all_chunks = parse_all_documents("data")

    print(f"Total chunks created: {len(all_chunks)}\n")

    for c in all_chunks:
        print(f"[{c.chunk_id}] type={c.chunk_type} | section={c.section_name}")
        print(f"   preview: {c.text[:80]}...")
        print()