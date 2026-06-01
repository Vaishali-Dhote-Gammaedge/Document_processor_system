# import json
# import pandas as pd


# # Load the JSON data (now a list of entities)
# with open('C:\\Users\\rkumar5\\Downloads\\final_result.json', 'r', encoding='utf-8') as f:
#     data_list = json.load(f)

# # Helper to extract fieldKey: value from a fieldValuesList
# def extract_fields(field_values_list):
#     return {item['fieldKey']: item.get('retrievedValue', '') for item in field_values_list}

# rows = []

# # Iterate over each entity (page extraction)
# for data in data_list:
#     # Top-level fields
#     top_fields = extract_fields(data.get('fieldValuesList', []))
#     # Each grid row
#     for grid in data.get('gridValuesList', []):
#         for row in grid.get('rowList', []):
#             row_fields = extract_fields(row.get('fieldValuesList', []))
#             # Merge top-level fields with row fields (row fields can override top-level if same key)
#             combined = {**top_fields, **row_fields}
#             rows.append(combined)

# print(top_fields)
# print(row_fields)
# # Get all unique column headers
# all_columns = set()
# for row in rows:
#     all_columns.update(row.keys())
# all_columns = list(all_columns)
# # print(rows)
# # Create DataFrame and write to Excel
# df = pd.DataFrame(rows, columns=all_columns)
# # print(df)
# df.to_excel('C:\\Users\\rkumar5\\Downloads\\output.xlsx', index=False)

import json
import pandas as pd

def extract_data(json_list):
    all_dataframes = []
    # print("items in json list", len(json_list))
    for item in json_list:
        # Extract common fields from fieldValuesList
        common_fields = {}
        for field in item.get('fieldValuesList', []):
            key = field.get('fieldKey')
            values = field.get('fieldValues', [])
            if values:
                common_fields[key] = values[0].get('retrievedValue')

        # Extract rows from gridValuesList
        rows = []
        grid_found = False
        for grid in item.get('gridValuesList', []):
            for row in grid.get('rowList', []):
                grid_found = True
                row_data = common_fields.copy()
                for field in row.get('fieldValuesList', []):
                    key = field.get('fieldKey')
                    values = field.get('fieldValues', [])
                    if values:
                        row_data[key] = values[0].get('retrievedValue')
                rows.append(row_data)

        # If no grid rows found, add the top-level fields as a single row
        if not grid_found and common_fields:
            rows.append(common_fields)

        df = pd.DataFrame(rows)
        all_dataframes.append(df)

    return all_dataframes


def extract_data_from_default_flow(json_body):

    """
    Extracts BOTH fieldValuesList AND gridValuesList data.
    Handles the flat gridValuesList structure.
    Returns {documentId: DataFrame}
    """
    
    # Unwrap if needed
    if "result" in json_body:
        json_body = json_body["result"]
        print(f"[DEBUG] Unwrapped result: {json_body}")
    if "final_response" in json_body:
        json_body = json_body["final_response"]
        print(f"[DEBUG] Unwrapped final_response: {json_body}")

    doc_dataframes = {}
    version = json_body.get('version', '1')
    print(f"[DEBUG] Processing version: {version}")
    
    # ========== EXTRACT TOP-LEVEL FIELDS ==========
    common_fields = {}
    doc_id = None
    
    # Version 1: fieldValuesList
    if 'fieldValuesList' in json_body:
        print("[DEBUG] Detected version 1 format (fieldValuesList)")
        for field in json_body.get('fieldValuesList', []):
            key = field.get('fieldKey') or field.get('fieldName')
            for fv in field.get('fieldValues', []):
                value = fv.get('retrievedValue')
                common_fields[key] = value
                if doc_id is None:
                    doc_id = fv.get('documentId')
    
    # Version 2: extractedData (can be a list of fieldValuesList entries or a flat dict)
    if 'extractedData' in json_body:
        extracted = json_body.get('extractedData', {})
        if isinstance(extracted, list):
            print("[DEBUG] Detected version 2 format (extractedData as list)")
            for field_item in extracted:
                key = field_item.get('fieldKey') or field_item.get('fieldName')
                for fv in field_item.get('fieldValues', []):
                    value = fv.get('retrievedValue')
                    common_fields[key] = value
                    if doc_id is None:
                        doc_id = fv.get('documentId')
        elif isinstance(extracted, dict):
            print("[DEBUG] Detected version 2 format (extractedData as dict)")
            for field_key, field_data in extracted.items():
                if isinstance(field_data, dict):
                    value = field_data.get('retrievedValue')
                else:
                    value = field_data
                common_fields[field_key] = value
    
    print(f"[DEBUG] Common fields: {common_fields}")
    print(f"[DEBUG] DocumentId: {doc_id}")
    
    # ========== EXTRACT GRID ROWS ==========
    print("[DEBUG] Processing gridValuesList...")
    rows = []
    grid_count = 0
    
    for grid_item in json_body.get('gridValuesList', []):
        # Version 1: gridValuesList has nested gridValues
        if 'gridValues' in grid_item:
            print("[DEBUG] Processing nested gridValues (version 1)")
            grid_doc_id = grid_item.get('documentId')
            
            for grid in grid_item.get('gridValues', []):
                grid_name = grid.get('gridName') or grid.get('gridKey')
                print(f"[DEBUG] Processing grid: {grid_name}")
                
                for row in grid.get('rowList', []):
                    grid_count += 1
                    row_data = {'documentId': grid_doc_id}
                    row_data.update(common_fields)
                    
                    for field in row.get('fieldValuesList', []):
                        key = field.get('fieldKey') or field.get('fieldName')
                        for fv in field.get('fieldValues', []):
                            value = fv.get('retrievedValue')
                            row_data[key] = value
                    
                    rows.append(row_data)
        
        # Version 2: gridValuesList is flat (no nested gridValues)
        else:
            print("[DEBUG] Processing flat gridValuesList (version 2)")
            grid_doc_id = grid_item.get('documentId')
            grid_name = grid_item.get('gridName') or grid_item.get('gridKey')
            print(f"[DEBUG] Processing grid: {grid_name}")
            
            for row in grid_item.get('rowList', []):
                grid_count += 1
                row_data = {'documentId': grid_doc_id}
                row_data.update(common_fields)
                
                for field in row.get('fieldValuesList', []):
                    key = field.get('fieldKey') or field.get('fieldName')
                    for fv in field.get('fieldValues', []):
                        value = fv.get('retrievedValue')
                        row_data[key] = value
                
                rows.append(row_data)
    
    print(f"[DEBUG] Total grid rows extracted: {grid_count}")
    
    # ========== IF NO GRID ROWS, ADD TOP-LEVEL ONLY ==========
    if grid_count == 0 and common_fields:
        print("[DEBUG] No grid rows found, using top-level fields only")
        row_data = {'documentId': doc_id or 'Unknown'}
        row_data.update(common_fields)
        rows.append(row_data)
    
    # ========== CREATE DATAFRAME ==========
    if rows:
        df = pd.DataFrame(rows)
        
        # Reorder columns: documentId first
        cols = df.columns.tolist()
        if 'documentId' in cols:
            cols.remove('documentId')
            df = df[['documentId'] + cols]
        
        print(f"[DEBUG] DataFrame columns: {list(df.columns)}")
        print(f"[DEBUG] DataFrame shape: {df.shape}")
        print(df)
        
        final_doc_id = rows[0].get('documentId', 'Unknown')
        doc_dataframes[final_doc_id] = df
    
    return doc_dataframes

# Load the JSON data
# with open('C:\\Users\\rkumar5\\Desktop\\final_result.json', 'r', encoding='utf-8') as f:
#     data = json.load(f)

# dfs = extract_data(data)

# #Export all dataframes to a single Excel file with separate sheets
# output_path = 'C:\\Users\\rkumar5\\Downloads\\extracted_data3.xlsx'
# with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
#     for i, df in enumerate(dfs):
#         sheet_name = f'Sheet{i+1}'
#         df.to_excel(writer, sheet_name=sheet_name, index=False)

# print(f"Data exported successfully to {output_path}")
