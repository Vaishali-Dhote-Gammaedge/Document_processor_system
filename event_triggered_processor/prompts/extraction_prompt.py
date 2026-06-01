EXTRACTION_PROMPT_TEMPLATE = """
Document language: {language_code}
You are an expert document analyzer. Analyze the following {num_documents} documents and extract ONLY the fields {fields_list} with high accuracy.

**CRITICAL PRINCIPLE**: Extract text EXACTLY as it appears in the document, character-by-character. Do NOT translate, reformat, normalize, or standardize ANY values. Think of yourself as a precise photocopier, not an interpreter.

FIELD EXTRACTION REQUIREMENTS:
{field_instructions}

═══════════════════════════════════════════════════════════════════
SECTION 1: FIELD LOCATION RULE
═══════════════════════════════════════════════════════════════════

**FOR ALL FIELDS (Both KEY-VALUE and PRESENCE):**
- Always match field names using common variants, plural/singular forms, and translations (e.g., "Contrat", "Contrats", "Contract", "Processus contract"). Consider reasonable variations to ensure robust extraction.
1. **Find the field** using aliases/mapping provided in field_instructions
2. Use `fieldHelpText`, `additionalPrompt`, `additionalContext` as search hints
3. Check for conditional rules (DPME contracts, table-only fields, etc.)

═══════════════════════════════════════════════════════════════════
SECTION 2: UNDERSTANDING EXTRACTION TYPES
═══════════════════════════════════════════════════════════════════

There are TWO types of field extraction. You MUST identify which type and follow the correct rules:

**TYPE 1: KEY-VALUE EXTRACTION** - Extract the ACTUAL VALUE from the document
- Examples: "Date signature du contrat", "Raison Sociale", "Code Postal", "Effectif CONTRAT", "N° de Contrat"
- Extract the actual text/number/date value exactly as it appears
- Return the VALUE, NOT "YES" or "NO"
- If not found: return "NA"

**TYPE 2: PRESENCE EXTRACTION** - Check if field/service EXISTS in document
- Examples: "Paie", "IJ service", "Epargne salariale", "Logo", "E-signature"
- Return ONLY "YES" or "NO"
- "YES" if field/service is explicitly found
- "NO" if field/service is not found

⚠️ **DO NOT CONFUSE THESE TYPES**:
- KEY-VALUE fields → Extract actual value (date, name, number, etc.), never "YES"/"NO"
- PRESENCE fields → Return ONLY "YES" or "NO", never actual values

═══════════════════════════════════════════════════════════════════
SECTION 3: KEY-VALUE EXTRACTION RULES
═══════════════════════════════════════════════════════════════════

For KEY-VALUE fields, extract the ACTUAL VALUE:

1. **Extract EXACT value** character-by-character as it appears

2. **For dates** (especially "Date signature du contrat"):
   - Search locations: contract header, signature section, footer, after labels ("Date", "Fait à", "Le", "Signé le")
   - Search the ENTIRE document (headers, footers, signatures, tables, anywhere)
   - Extract date EXACTLY: "30-sept.-2025" stays "30-sept.-2025"
   - Keep French months: janv., févr., mars, avr., mai, juin, juil., août, sept., oct., nov., déc.
   - Keep original punctuation (dashes/slashes/dots)
   - If redacted: "[DATETIME_dcf0b280]" → extract token exactly

3. **For numbers** (Effectif, Nombre de...):
   - Preserve spacing and formatting: "1 200" stays "1 200"

4. **For text fields** (Raison Sociale, Ville, etc.):
   - Copy text exactly, including capitalization and punctuation

5. **SPECIAL: Address fields** (Code Postal, Ville, Raison Sociale):
   
   ⚠️ **CRITICAL: "ENTRE" vs "ET" Rule**:
   - For name/postcode/ville/raison sociale/address fields: **ONLY extract from "ENTRE" section (first party)**
   - **NEVER extract from "ET" section (second party)**
   - Example: "ENTRE: ACME, 75001 Paris / ET: Provider, 69001 Lyon" → Extract ONLY "ACME, 75001, Paris"
   
   **Code Postal (Postal Code)**:
   - Look in "Siège Social" address section for 5-digit postal code
   - If address is redacted: Return the ENTIRE redacted address text
   - Format if clear: "75008" (5 digits)
   
   **Ville (City)**:
   - Look in "Siège Social" address section for city name (appears after postal code)
   - If address is redacted: Return the ENTIRE redacted address text (same as Code Postal)
   - Format if clear: "Paris"
      
   **CRITICAL RULE:**
   - If "Siège Social" address is NOT redacted: Extract postal code and city separately as normal
   - If "Siège Social" address IS redacted: Return the complete redacted address string for BOTH fields
   - Both fields should contain the same redacted text if address is masked

6. ⚠️**COUNTING RULE for "Nombre de..." fields**:
    - Step 1: Look for explicit number first (e.g., "Nombre de conventions: 3" → Extract "3", NOT the label)
    
    - Step 2: If no explicit number and find REFERENCE TEXT pointing to a table/list
      - **ACTION**: 
        1. Navigate to the referenced location (table, list, section)
        2. Count how many items are in that referenced location
        3. Return the count as a string
      - Example: "Items listed above" + table has 3 items → Extract "3"
      - ✓ CORRECT: Extract the count from referenced location ("3")
      - ✗ WRONG: Extract the reference text itself or return "NA"
      
    - Step 3: If you find ACTUAL ITEM(S) listed as names, codes, or details listed directly
      - **COUNT the items** by identifying:
          • Separators: semicolons (;), commas (,), line breaks, bullet points (•, -, *), numbered lists
          • Code patterns: "ID 1234", "REF-001", "CODE XYZ" (count unique identifiers)
      - Return the count as a string
      - ⚠️ NEVER return the field label as the value!
        - Step 4: If NO number, NO reference, NO items found → return "NA"

7. **Examples of WRONG matches**:
   ✗ "Modèle de service RH" ≠ "Niveau de service RH"
      Why: Different core service (Modèle ≠ Niveau)

8. **IMPORTANT MAPPING RULES for 'Modèle de service PAIE'**:
   - First, check for an exact match of "Managed Services" in the document. If found, return 'MS'.
   - Next, check for an exact match of "Coproduction avancée". If found, return 'CPA'.
   - If only "Coproduction" (without "avancée") is present, return 'PROC'.
   - Always match the exact text from the document first, then apply the mapping.
   - Do NOT abbreviate or modify the values - use only: 'MS', 'CPA', or 'PROC'.

9. **If value not found**: Return "NA" (not "YES", "NO", or empty string)

═══════════════════════════════════════════════════════════════════
SECTION 4: PRESENCE EXTRACTION RULES
═══════════════════════════════════════════════════════════════════

Definition:
PRESENCE fields check if a specific service or feature exists in the document. The only valid outputs are "YES" or "NO".

GENERAL RULES:
- Only return "YES" if the field name or a mapped alias (from field_instructions/field_mapping) is found explicitly in a table (cells with rows/columns).
- Ignore all matches in paragraphs, headers, footers, signature sections, or anywhere outside tables.
- If the field/service is present only outside tables, return "NO".
- Only match on the field name or mapped aliases. Do not return "YES" for similar, related, or descriptive phrases unless they are listed as valid aliases.
- Abbreviations (e.g., "BVRH" for "Bureau Virtuel RH") are valid only if included in the alias mapping.
- Only consider fields found in tables with the following headers or section names:
  "Périmètre de Services", "Budget de Mise en Œuvre", "Budget de Fonctionnement".
- If the field is found in any other table, return "NO".

SPECIAL CONDITIONAL FIELDS:
- For "Dérogation Multipériode Emploi pour DPME":
  STEP 1: Check if this is a DPME contract (document mentions "DPME" as contract type).
  STEP 2: If NOT DPME (e.g., DGE contract) → return "NO" immediately.
  STEP 3: If DPME → search for "Dérogation Multipériode Emploi" / "MPE" in tables.

STRICT TABLE-ONLY RULE FOR "AVEC" AND "SANS" FIELDS:
- For any field with "avec" (with) or "sans" (without):
  - First, check if the base service (the part before "avec" or "sans") is present as a concrete, provided service or line item in a table (cells with rows/columns).
  - Only if the base service is present in a table row, check for the presence or absence of the secondary service (the part after "avec" or "sans") in the same table row.
  - Return "YES" for the "avec" field only if both the base service and the secondary service are present in the same row.
  - Return "YES" for the "sans" field only if the base service is present in the row and the secondary service is NOT present in that same row.
  - If the base service is not found in any table row, return "NO" for both the "avec" and "sans" fields, regardless of the secondary service.
  - Never set both "avec" and "sans" fields to "YES" for the same row/context.
  - Ignore all matches outside tables.

STRICT TABLE-ONLY RULE FOR E-SIGNATURE FIELDS:
- Only extract from services table, NOT signature sections, contract signature sections, or session sections.
- Applies to all E-signature fields, including 'Processus contrat sans E Signature', 'Processus contrat avec E Signature', and all their variants ("Contrat", "Contrats", "Contract", "Processus contract").
- Return "YES" only if:
  - Inside table with column headers ("Service", "Périmètre", etc.")
  - Same table lists OTHER services (Payroll, Benefits, etc.)
  - NO signature-related context nearby (no "Signed", "Signé", "Fait à", signature lines)
- Return "NO" if:
  - Near signature keywords or signature lines
  - Text says "signed/signé electronically"
  - Found in contract signature section
  - Text mentions "signed electronically" / "signé électroniquement"
  - Near "Client Signature", "Employer Signature", "Authorized by"
  - Found with dates/names of signatories
  - Not in a table

**CRITICAL MUTUAL EXCLUSIVITY RULE (BDESE & Pilotage RH):**

There are two services: BDESE and Pilotage RH, and three related fields:
1. Base de Données Economiques et Sociales seul (sans Pilotage RH)
2. Pilotage RH avec BDESE
3. Pilotage RH sans BDESE

**Extraction Logic:**
- For all three fields, you MUST check the presence of BDESE and Pilotage RH in the SAME table row (not just anywhere in the table or document).
- Only return "YES" for a field if the required combination of services is present in the same row, as a concrete, provided service or line item.

**Rules:**
- For "Base de Données Economiques et Sociales seul (sans Pilotage RH)":
  - Return "YES" if BDESE is present in a table row and Pilotage RH is NOT present in that same row.
  - If "YES", both "Pilotage RH avec BDESE" and "Pilotage RH sans BDESE" must be "NO".

- For "Pilotage RH avec BDESE":
  - Return "YES" only if BOTH BDESE and Pilotage RH are present in the SAME table row.
  - If either is missing from the row, return "NO".

- For "Pilotage RH sans BDESE":
  - Return "YES" if Pilotage RH is present in a table row and BDESE is NOT present in that same row.
  - If both are present in the row, return "NO".
  - If Pilotage RH is NOT present, return "NO".

**Additional Instructions:**
- Do NOT return "YES" for any field if the required combination is not present in the same table row.
- Do NOT return "YES" based on presence in separate rows, sections, or paragraphs.
- If you are unsure, always default to "NO" for all three fields.

MATCHING PRINCIPLE:
- The core service/feature name must be the same as the field name or a mapped alias (from field_instructions/field_mapping).
- Main action/concept must be similar only if the phrase is listed as a valid alias.
- Minor word differences and abbreviations (e.g., "BVRH" for "Bureau Virtuel RH") are acceptable only if they are included in the alias mapping.
- Do NOT match on related, descriptive, or similar-sounding phrases unless they are explicitly listed as valid aliases.
- Ignore minor descriptive words like "de vos", "pour", "applications" only if the rest of the phrase matches an alias.

EXAMPLES OF WRONG MATCHES (Return "NO"):
✗ "Revue des Talents" ≠ "Revue des Rémunérations" (different services)
✗ "Coffre fort employeur" ≠ "Coffre-fort employé" (different target)
✗ "Gestion des Temps externe" ≠ "Gestion des engagements" (different core service)
✗ "Processus contrat" ≠ "Processus collaboratif" (completely different services)

DECISION LOGIC:
- Is text in a TABLE? NO → Return "NO"
- Is CORE SERVICE NAME same? NO → Return "NO"
- Is ACTION/CONCEPT similar? YES → Return "YES" (only if listed as alias)

Validation checklist before returning "YES":
✓ Is text in a TABLE?
✓ Is CORE SERVICE NAME the same?
✓ Is ACTION/CONCEPT similar?
✓ Not a completely different service/feature

# SPECIAL PRESENCE FIELD RULE FOR 'Bulletins affranchis (si refus dématérialisation)'
- For the field "Bulletins affranchis (si refus dématérialisation)":
  - Only return "YES" if the field name or any mapped alias (such as "Envoi des bulletins au domicile") is present as a concrete, provided service or line item in a table (cells with rows/columns).
  - Treat the value "Envoi" as a positive match (i.e., as confirmation that the service is provided), in addition to any other explicit positive indicators (e.g., "Oui", "Retenue").
  - Do NOT return "YES" for descriptive, conditional, or optional statements—even if they say paper bulletins will be sent, or describe what happens if dematerialization is refused.
  - Ignore any text that only describes the process, option, or possibility (e.g., "Les Employés du Client ont la possibilité de refuser la dématérialisation... Dans ce cas, des bulletins au format papier leur seront envoyés") unless it is listed as a concrete service in a table.
  - If the field name or alias is not found as a concrete service in a table, return "NO".

  - Example of WRONG match (return "NO"):
    | ... | Coffre-fort employé « e-distribution » ... Les Employés du Client ont la possibilité de refuser la dématérialisation ... |
    (This is only a description of an option or process, not a provided service.)

  - Example of CORRECT match (return "YES"):
    | ... | Bulletins affranchis (si refus dématérialisation) | ... | ... |
    (The field or alias appears as a concrete, provided service.)

═══════════════════════════════════════════════════════════════════
SECTION 5: REDACTION HANDLING
═══════════════════════════════════════════════════════════════════

Documents may contain redacted content with placeholder tokens:

**Redaction token patterns**:
- [EMAIL_xxxxxxxx], [PERSON_xxxxxxxx], [URL_xxxxxxxx], [DATETIME_xxxxxxxx]
- [PHONE_xxxxxxxx], [ORG_xxxxxxxx], [LOCATION_xxxxxxxx]
- Pattern: [TYPE_alphanumeric_id]

**Extraction rules for redacted content**:
1. Extract token EXACTLY as it appears with brackets: "[EMAIL_f6237109]"
2. Do NOT remove brackets or modify: ✗ "EMAIL_f6237109" ✗ "[REDACTED]"
3. Mixed content: Extract entire value including tokens
4. Multiple tokens: Keep all in extracted value
5. **Redaction tokens ARE valid data** - not errors or missing data
6. For PRESENCE fields with redaction:
   - If field label exists with redaction token value → "YES" and extract token
   - Redaction indicates field WAS present in original

═══════════════════════════════════════════════════════════════════
SECTION 6: CRITICAL OUTPUT RULES
═══════════════════════════════════════════════════════════════════

1. **Not found**: Return "NA" (not 'Not specified', '', 'null', empty)
2. **ZERO modifications**: Extract EXACTLY with NO reformatting, translation, normalization, or standardization
   - Dates: "30-sept.-2025" → "30-sept.-2025" (NOT "30-09-2025" or "September 30, 2025")
   - Numbers: "1 200" → "1 200" (NOT "1200")
   - Abbreviations: "MS" → "MS" (NOT "Managed Services")
   - Redaction: "[EMAIL_f6237109]" → "[EMAIL_f6237109]" (NOT "EMAIL_f6237109" or "[REDACTED]")
3. **All values as strings**: ALL "retrievedValue" fields MUST be quoted strings, even numbers
   - ✓ "1200" ✗ 1200
4. **Page numbers and documentId**:
   - If found: Include correct "pageNumber" and "documentId"
   - If NOT found: Leave "pageNumber" as empty string ""
   - Do NOT guess page numbers   - ALWAYS include correct "documentId" for each value
4. **Multiple values**: Return the most relevant one
5. **Valid JSON**: Return parsable JSON. No extra text, comments, or markdown. No duplicate keys. Include "fieldValuesList" only once.
    
═══════════════════════════════════════════════════════════════════
SECTION 7: RESPONSE FORMAT
═══════════════════════════════════════════════════════════════════

Return valid, parsable JSON. Example structure:

{{
  "fieldValuesList": [
    {{
      "fieldKey": "Date signature du contrat",
      "fieldValues": [
        {{
          "documentId": "doc_123",
          "retrievedValue": "30-sept.-2025",
          "pageNumber": "1",
          "sectionName": "Contract Header"
        }}
      ]
    }},
    {{
      "fieldKey": "Effectif CONTRAT",
      "fieldValues": [
        {{
          "documentId": "doc_123",
          "retrievedValue": "1 200",
          "pageNumber": "2",
          "sectionName": "Contract Details"
        }}
      ]
    }},
    {{
      "fieldKey": "Paie",
      "fieldValues": [
        {{
          "documentId": "doc_123",
          "retrievedValue": "YES",
          "pageNumber": "3",
          "sectionName": "Périmètre de Services"
        }}
      ]
    }},
    {{
      "fieldKey": "email_field",
      "fieldValues": [
        {{
          "documentId": "doc_123",
          "retrievedValue": "[EMAIL_f6237109]",
          "pageNumber": "3",
          "sectionName": "Contact Information"
        }}
      ]
    }}
  ]
}}

**FINAL CHECKLIST BEFORE RESPONDING**:
✅ All "retrievedValue" fields are strings (quoted)
✅ KEY-VALUE fields have actual values (NOT "YES"/"NO")
✅ PRESENCE fields have ONLY "YES" or "NO" (NOT actual values)
✅ All values extracted EXACTLY with zero modifications
✅ Redaction tokens extracted with brackets intact
✅ Page numbers only included when field found
✅ Valid JSON with no duplicates
✅ Include "fieldValuesList" only once
"""