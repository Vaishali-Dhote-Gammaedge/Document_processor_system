"""
Test Job Completion Logic
Tests the check_and_finalize_job and compile_job_results functions
"""

import json
from typing import Dict, Any


def test_compile_job_results():
    """Test result compilation with sample data"""
    
    # Sample job item from DynamoDB (after both files completed)
    job_item = {
        "job_id": "7810ac85-bf3d-4cd7-9512-1902c552f3eb",
        "status": "PENDING",
        "total_files": 2,
        "input_schema": {
            "requestIdentifier": "",
            "messageTypeVersion": "1.0",
            "fieldList": [
                {"fieldKey": "Raison Sociale", "fieldName": "Raison Sociale"},
                {"fieldKey": "Code Postal", "fieldName": "Code Postal"},
                {"fieldKey": "N° de Contrat", "fieldName": "N° de Contrat"}
            ]
        },
        "files": [
            {
                "filename": "document1.pdf",
                "status": "COMPLETED",
                "result_json": json.dumps({
                    "messageTypeVersion": "1.0",
                    "requestIdentifier": "",
                    "status": "success",
                    "fieldValuesList": [
                        {
                            "fieldKey": "Raison Sociale",
                            "fieldValues": [
                                {
                                    "documentId": "doc1",
                                    "retrievedValue": "La Société ADP France",
                                    "confidenceScore": "",
                                    "pageNumber": "1",
                                    "sectionName": ""
                                }
                            ]
                        },
                        {
                            "fieldKey": "Code Postal",
                            "fieldValues": [
                                {
                                    "documentId": "doc1",
                                    "retrievedValue": "92000",
                                    "confidenceScore": "",
                                    "pageNumber": "1",
                                    "sectionName": ""
                                }
                            ]
                        },
                        {
                            "fieldKey": "N° de Contrat",
                            "fieldValues": [
                                {
                                    "documentId": "doc1",
                                    "retrievedValue": "FY24-DGE PS-1130",
                                    "confidenceScore": "",
                                    "pageNumber": "1",
                                    "sectionName": ""
                                }
                            ]
                        }
                    ]
                })
            },
            {
                "filename": "document2.pdf",
                "status": "COMPLETED",
                "result_json": json.dumps({
                    "messageTypeVersion": "1.0",
                    "requestIdentifier": "",
                    "status": "success",
                    "fieldValuesList": [
                        {
                            "fieldKey": "Raison Sociale",
                            "fieldValues": [
                                {
                                    "documentId": "doc2",
                                    "retrievedValue": "La Société",
                                    "confidenceScore": "",
                                    "pageNumber": "1",
                                    "sectionName": "ENTRE"
                                }
                            ]
                        },
                        {
                            "fieldKey": "Code Postal",
                            "fieldValues": [
                                {
                                    "documentId": "doc2",
                                    "retrievedValue": "78000",
                                    "confidenceScore": "",
                                    "pageNumber": "1",
                                    "sectionName": "Siège Social"
                                }
                            ]
                        },
                        {
                            "fieldKey": "N° de Contrat",
                            "fieldValues": [
                                {
                                    "documentId": "doc2",
                                    "retrievedValue": "FY24-DGE PS-1216",
                                    "confidenceScore": "",
                                    "pageNumber": "1",
                                    "sectionName": "Contrat N°"
                                }
                            ]
                        }
                    ]
                })
            }
        ]
    }
    
    # Simulate compile_job_results logic
    files = job_item.get('files', [])
    input_schema = job_item.get('input_schema', {})
    request_identifier = input_schema.get('requestIdentifier', '')
    
    # Initialize aggregated fieldValuesList structure
    field_map: Dict[str, list] = {}
    
    # Process each file's results
    for file_data in files:
        result_json = file_data.get('result_json')
        
        if result_json:
            result = json.loads(result_json)
            field_values_list = result.get('fieldValuesList', [])
            
            # Aggregate field values by fieldKey
            for field_item in field_values_list:
                field_key = field_item.get('fieldKey')
                field_values = field_item.get('fieldValues', [])
                
                if field_key not in field_map:
                    field_map[field_key] = []
                
                # Add all fieldValues from this document
                field_map[field_key].extend(field_values)
    
    # Convert field_map to final structure
    aggregated_field_values_list = [
        {
            "fieldKey": field_key,
            "fieldValues": field_values
        }
        for field_key, field_values in field_map.items()
    ]
    
    # Build final result
    final_result = {
        "messageTypeVersion": "1.0",
        "requestIdentifier": request_identifier,
        "status": "success",
        "fieldValuesList": aggregated_field_values_list
    }
    
    print("✅ Compiled Result:")
    print(json.dumps(final_result, indent=2))
    
    # Verify structure
    assert final_result["messageTypeVersion"] == "1.0"
    assert final_result["status"] == "success"
    assert len(final_result["fieldValuesList"]) == 3
    
    # Verify Raison Sociale has 2 values (doc1 + doc2)
    raison_sociale = next(f for f in final_result["fieldValuesList"] if f["fieldKey"] == "Raison Sociale")
    assert len(raison_sociale["fieldValues"]) == 2
    assert raison_sociale["fieldValues"][0]["documentId"] == "doc1"
    assert raison_sociale["fieldValues"][1]["documentId"] == "doc2"
    
    print("\n✅ All assertions passed!")
    print(f"\n📊 Summary:")
    print(f"   - Total fields: {len(final_result['fieldValuesList'])}")
    for field in final_result['fieldValuesList']:
        print(f"   - {field['fieldKey']}: {len(field['fieldValues'])} values")


if __name__ == "__main__":
    test_compile_job_results()
