ImageToLLM_GRID_PROMPT = """
=== TABLE/GRID EXTRACTION (MANDATORY) ===
IMPORTANT: Your final JSON response MUST contain both the regular field keys AND 'gridValuesList' as a top-level key.
Final JSON structure: {{"<fieldKey1>": "<value1>", ..., "gridValuesList": [...]}}

Extract the following tables into gridValuesList:

{grid_table_definitions}
CRITICAL: For each table above, in every row's fieldValuesList use EXACTLY the fieldKey values listed for that table — do NOT use 'col1', 'col2' or any other generic names.
Each row = one object in rowList, with order starting from "1".

gridValuesList format (ALL tables MUST appear as separate entries):
{grid_values_example}
MANDATORY EMPTY-TABLE RULE: If no rows are found in the document for a requested table, you MUST still include that table in gridValuesList with a single row where every fieldKey has retrievedValue "NA" and all metadata fields (pageNumber, sectionName, confidenceScore) are empty strings "".
  DO NOT return an empty rowList [] for any requested grid — always return at least one row (with NA values if no data found).
DO NOT omit any table: {all_grid_keys}. Each table MUST appear as a separate object in gridValuesList.
"""


RawTextToLLM_GRID_PROMPT = """
=== MANDATORY GRID EXTRACTION ===
CRITICAL: Your JSON response MUST include BOTH 'fieldValuesList' AND each grid key listed below as top-level keys.
For each grid key, return a flat list of compact row objects (one per table row).
Row format: {{"p":"<pageNum>","s":"<sectionName>","c":"<confidenceScore>","FieldKey1":"val","FieldKey2":"val",...}}
  p=pageNumber, s=sectionName, c=confidenceScore (0-1). All other keys = exact fieldKey names below.

MANDATORY EMPTY-TABLE RULE: If no rows are found in the document for a requested grid key, you MUST still include that grid key as a top-level key with a single row where ALL field values are "NA", p="", s="", c="".
  Example for an empty grid: "gridKey": [{{"p":"","s":"","c":"","fieldKey1":"NA","fieldKey2":"NA"}}]
  DO NOT return an empty array [] for any requested grid — always return at least one row (with NA values if no data found).

Grids to extract (use EXACT key names as top-level JSON keys):
{grid_definitions}
Required output shape (ALL grid keys MUST appear as top-level keys):
{{"fieldValuesList": [...], {grid_example}}}

DO NOT omit any grid key: {all_grid_keys}. DO NOT nest them inside fieldValuesList.
"""