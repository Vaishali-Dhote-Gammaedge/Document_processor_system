"""
LangGraph state machine definition for document processing workflow.

This module defines the StateGraph that orchestrates the document processing pipeline:
extract_text -> redact_pii -> extract_fields -> unmask_values -> format_response
"""

import logging
from langgraph.graph import StateGraph, START, END

from workflows.state import ProcessingState
from workflows.nodes import (
    extract_text_node,
    redact_pii_node,
    extract_fields_node,
    unmask_values_node,
    format_response_node,
    export_to_excel_node_default,
)
from workflows.v0_nodes import resolve_doc_type_and_schema_node
from workflows.payslip_nodes import (
    prepare_payslip_node,
    redact_text_payslip_node,
    mask_images_payslip_node,
    extract_per_page_payslip_node,
    format_payslip_output_node,
    export_to_excel_node,
    mask_text_payslip_node
    )

from workflows.global_payslip_nodes import (
    prepare_payslip_node_global,
    redact_text_payslip_node_global,
    mask_images_payslip_node_global,
    extract_per_page_payslip_node_global,
    format_payslip_output_node_global,
    export_to_excel_node_global,
    mask_text_payslip_node_global)

from workflows.WelcomePack_nodes import (
    extract_AutoClassification_text_node,
    redact_AutoClassification_pii_node,
    classify_AutoClassification_llm_node,
    unmask_AutoClassification_values_node,
    format_AutoClassification_response_node
)

from workflows.generic_nodes import (
    generic_extract_text_node,
    generic_redact_pii_node,
    generic_extract_fields_node,
    generic_unmask_values_node,
    generic_format_response_node
)

# ============================================================================
# DEFAULT EXTRACTION NODES (Text-based with document_context)
# ============================================================================
from workflows.Default_Extraction_node import (
    default_extract_text_node,
    default_redact_pii_node,
    default_LLM_node,
    default_unmask_values_node,
    default_format_response_node
)

# Import Generic Image Extraction nodes
from workflows.Gneric_Img_Extrct_node import (
    node1_ocr_extraction,
    node2_pii_redaction,
    node3_pii_polygon_mapping,
    node4_image_masking,
    node5_vision_llm_extraction,
    node6_unredaction,
    node7_format_validate,
    node8_export_to_excel_node_default
)

#Import Classification Validation Nodes
from workflows.classification_validation_nodes import(
    extract_classification_text_node,
    redact_classification_text_pii_node,
    validate_classification_llm_node,
    unmask_classification_values_node,
    format_classification_response_node
)
# Import Version 2e nodes (large-PDF variant of version 2)
from workflows.v2e_nodes import (
    v2e_extract_text,
    v2e_redact_pii,
    v2e_locate_pages,
    v2e_image_extraction,
    v2e_consolidate,
    route_after_v2e_extract,
)
from aws_lambda_powertools import Logger
logger = Logger(service="event-processor-v3-langgraph")

def route_initial(state: ProcessingState) -> str:
    """Route to appropriate processing flow based on file category"""
    file_category = state.get("file_category", "contract")  # Default to contract if not specified
    client_prompt = state.get("client_prompt")
    version = state.get("version", "1") # Default to 1 if not specified 
    
    logger.info(f"Routing document with version: {version}")
    if client_prompt:
        logger.info(f"Triggered generic node , client-prompt : {client_prompt}")
        return "generic_extract_text"
    
    if version == "0":
        logger.info("Triggered version 0 unified pipeline (text extract + classify + schema-driven extraction)")
        return "v0_extract_text"
    elif version == "1":
        logger.info("Triggered rawTextToLLM workflow")
        return "extract_text"
    elif version == "2":
        logger.info("Triggered imageToLLM workflow")
        return "generic_image_ocr"
    elif version == "2e":
        logger.info("Triggered imageToLLM (v2e) large-PDF workflow")
        return "v2e_extract_text"
    elif version == "0b":
        logger.info("Triggered version 0b: Image vision + Auto-classification pipeline")
        return "v2a_image_ocr"
    elif version == "3":
        logger.info("Triggered payslip workflow")
        return "prepare_payslip_global"
    elif version == "4":
        logger.info("Triggered AutoClassification_Keywords(OCR)Or_Categories(LLM) workflow")
        return "extract_AutoClassification_text" 
    elif version == "5":
        logger.info("Triggered Validation_Classification workflow")
        return "extract_classification_text"
    elif version == "6":
        logger.info("Triggered contract workflow")
        return "extract_text"
    else:
        return "extract_text"  # Contract pipeline (or unknown types default to contract)

def create_processing_graph():
    """
    Create and compile the document processing graph.
    
    Returns:
        Compiled LangGraph StateGraph ready for invocation
    """
    # Create the graph
    workflow = StateGraph(ProcessingState)
    
    # ============================================================================
    # VERSION 0 PIPELINE NODES
    # Flow: v0_extract_text -> v0_redact_pii -> v0_resolve_schema -> extract_fields
    #       -> unmask_values -> format_response -> export_to_excel_default
    # ============================================================================
    workflow.add_node("v0_extract_text", extract_text_node)
    workflow.add_node("v0_redact_pii", redact_pii_node)
    workflow.add_node("v0_resolve_schema", resolve_doc_type_and_schema_node)
    workflow.add_node("v0_extract_fields", extract_fields_node)
    workflow.add_node("v0_unmask_values", unmask_values_node)
    workflow.add_node("v0_format_response", format_response_node)
    workflow.add_node("v0_export_to_excel", export_to_excel_node_default)

    # Add contract/default pipeline nodes
    workflow.add_node("extract_text", extract_text_node)
    workflow.add_node("redact_pii", redact_pii_node)
    workflow.add_node("extract_fields", extract_fields_node)
    workflow.add_node("unmask_values", unmask_values_node)
    workflow.add_node("format_response", format_response_node)
    workflow.add_node("export_to_excel_default", export_to_excel_node_default)  # Add export node to contract pipeline for testing
    
    # Add payslip pipeline nodes
    workflow.add_node("prepare_payslip", prepare_payslip_node)
    workflow.add_node("redact_text_payslip", redact_text_payslip_node)
    workflow.add_node("mask_text_payslip", mask_text_payslip_node)
    workflow.add_node("mask_images_payslip", mask_images_payslip_node)
    workflow.add_node("extract_per_page_payslip", extract_per_page_payslip_node)
    workflow.add_node("format_payslip_output", format_payslip_output_node)  
    workflow.add_node("export_to_excel", export_to_excel_node)  
   
   #Add global payslip pipeline nodes
    workflow.add_node("prepare_payslip_global", prepare_payslip_node_global)
    workflow.add_node("redact_text_payslip_global", redact_text_payslip_node_global)
    workflow.add_node("mask_text_payslip_global", mask_text_payslip_node_global)
    workflow.add_node("mask_images_payslip_global", mask_images_payslip_node_global)
    workflow.add_node("extract_per_page_payslip_global", extract_per_page_payslip_node_global)
    workflow.add_node("format_payslip_output_global", format_payslip_output_node_global)
    workflow.add_node("export_to_excel_global", export_to_excel_node_global)
     
   # Add Welcome pack pipeline nodes (using new WelcomePack_nodes.py)
    workflow.add_node("extract_AutoClassification_text", extract_AutoClassification_text_node)
    workflow.add_node("redact_AutoClassification_pii", redact_AutoClassification_pii_node)  
    workflow.add_node("classify_AutoClassification_llm", classify_AutoClassification_llm_node)
    workflow.add_node("unmask_AutoClassification_values", unmask_AutoClassification_values_node)  
    workflow.add_node("format_AutoClassification_response", format_AutoClassification_response_node)

    #Add Generic Nodes Which Runs Only If THe client Prompt is Present
    workflow.add_node("generic_extract_text", generic_extract_text_node)
    workflow.add_node("generic_redact_pii", generic_redact_pii_node)
    workflow.add_node("generic_extract_fields", generic_extract_fields_node)
    workflow.add_node("generic_unmask_values", generic_unmask_values_node)
    workflow.add_node("generic_format_response", generic_format_response_node)
    
    # ============================================================================
    # DEFAULT EXTRACTION WORKFLOW NODES (Text-based with document_context)
    # ============================================================================
    workflow.add_node("default_extract_text", default_extract_text_node)
    workflow.add_node("default_redact_pii", default_redact_pii_node)
    workflow.add_node("default_LLM", default_LLM_node)
    workflow.add_node("default_unmask_values", default_unmask_values_node)
    workflow.add_node("default_format_response", default_format_response_node)
    
    # ============================================================================
    # Add Generic Image Extraction Pipeline Nodes
    # ============================================================================
    workflow.add_node("generic_image_ocr", node1_ocr_extraction)
    workflow.add_node("generic_image_pii_redaction", node2_pii_redaction)
    workflow.add_node("generic_image_polygon_mapping", node3_pii_polygon_mapping)
    workflow.add_node("generic_image_masking", node4_image_masking)
    workflow.add_node("generic_image_vision_extraction", node5_vision_llm_extraction)
    workflow.add_node("generic_image_unredaction", node6_unredaction)
    workflow.add_node("generic_image_format", node7_format_validate)
    workflow.add_node("generic_image_export_to_excel", node8_export_to_excel_node_default)

    # ============================================================================
    # VERSION 2a PIPELINE NODES
    # Flow: ocr -> pii_redact -> polygon_map -> image_mask -> resolve_schema
    #       -> vision_extraction -> unredaction -> format -> export
    # ============================================================================
    workflow.add_node("v2a_image_ocr", node1_ocr_extraction)
    workflow.add_node("v2a_pii_redaction", node2_pii_redaction)
    workflow.add_node("v2a_polygon_mapping", node3_pii_polygon_mapping)
    workflow.add_node("v2a_image_masking", node4_image_masking)
    workflow.add_node("v2a_resolve_schema", resolve_doc_type_and_schema_node)
    workflow.add_node("v2a_vision_extraction", node5_vision_llm_extraction)
    workflow.add_node("v2a_unredaction", node6_unredaction)
    workflow.add_node("v2a_format", node7_format_validate)
    workflow.add_node("v2a_export_to_excel", node8_export_to_excel_node_default)

    # ============================================================================
    # Add Classification Validation Pipeline Nodes
    # ============================================================================
    workflow.add_node("extract_classification_text",extract_classification_text_node)
    workflow.add_node("redact_classification_text_pii", redact_classification_text_pii_node)
    workflow.add_node("validate_classification_llm",validate_classification_llm_node)
    workflow.add_node("unmask_classification_values",unmask_classification_values_node)
    workflow.add_node("format_classification_response",format_classification_response_node)
    
    # ============================================================================
    # Add Version 2e Pipeline Nodes (large-PDF variant of version 2)
    # ============================================================================
    workflow.add_node("v2e_extract_text", v2e_extract_text)
    workflow.add_node("v2e_redact_pii", v2e_redact_pii)
    workflow.add_node("v2e_locate_pages", v2e_locate_pages)
    workflow.add_node("v2e_image_extraction", v2e_image_extraction)
    workflow.add_node("v2e_consolidate", v2e_consolidate)
    workflow.add_node("v2e_export_to_excel", node8_export_to_excel_node_default)
    
    logger.info(f"Registered nodes: {list(workflow.nodes.keys())}")
    # Define edges (linear flow with error handling)
    workflow.add_conditional_edges(START, route_initial)

    # extract_text -> redact_pii (for contracts only, not welcome pack)
    workflow.add_conditional_edges(
        "extract_text",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "redact_pii",
            "error": END
        }
    )
    
    # Rest of contract pipeline (unchanged)
    workflow.add_conditional_edges(
        "redact_pii",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "extract_fields",  # ✅ Skip classification, go directly to extract_fields
            "error": END
        }
    )
    # classification -> extract_fields (or END on error)
    # workflow.add_conditional_edges(
    #     "classification",
    #     lambda state: "error" if state.get("error") else "continue",
    #     {
    #         "continue": "extract_fields",
    #         "error": END
    #     }
    # )

    # extract_fields -> unmask_values (or END on error)
    workflow.add_conditional_edges(
        "extract_fields",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "unmask_values",
            "error": END
        }
    )
    
    # unmask_values -> format_response (or END on error)
    workflow.add_conditional_edges(
        "unmask_values",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "format_response",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "format_response",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "export_to_excel_default",
            "error": END
        }
    )    
    # format_response -> END
    workflow.add_edge("export_to_excel_default", END)
    
    #Payslip pipeline edges
    # prepare_payslip -> redact_text_payslip (or END on error)
    workflow.add_conditional_edges(
        "prepare_payslip",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "redact_text_payslip",
            "error": END
        }
    )
    
    # redact_text_payslip -> mask_images_payslip (or END on error)
    workflow.add_conditional_edges(
        "redact_text_payslip",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "mask_text_payslip",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "mask_text_payslip",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "mask_images_payslip",
            "error": END
        }
    )

    # mask_images_payslip -> extract_per_page_payslip (or END on error)
    workflow.add_conditional_edges(
        "mask_images_payslip",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "extract_per_page_payslip",
            "error": END
        }
    )
    
    # extract_per_page_payslip -> format_payslip_output (or END on error)
    workflow.add_conditional_edges(
        "extract_per_page_payslip",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "format_payslip_output",
            "error": END
        }
    )
    
    # format_payslip_output -> END
    # workflow.add_edge("format_payslip_output", END)
    
    workflow.add_conditional_edges(
        "format_payslip_output",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "export_to_excel",
            "error": END
        }
    )

    # workflow.add_edge("export_to_excel", END)
    workflow.add_edge("export_to_excel", END)

    #Global Payslip pipeline edges
    # prepare_payslip -> redact_text_payslip (or END on error)
    workflow.add_conditional_edges(
        "prepare_payslip_global",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "redact_text_payslip_global",
            "error": END
        }
    )
    
    # redact_text_payslip -> mask_images_payslip (or END on error)
    workflow.add_conditional_edges(
        "redact_text_payslip_global",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "mask_text_payslip_global",
            "error": END
        }
    )
    
    # mask_images_payslip -> extract_per_page_payslip (or END on error)
    workflow.add_conditional_edges(
        "mask_text_payslip_global",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "mask_images_payslip_global",
            "error": END
        }
    )

    workflow.add_conditional_edges(
        "mask_images_payslip_global",
        lambda state: "error" if state.get("error") else "continue",
        { 
            "continue": "extract_per_page_payslip_global",
            "error": END
        } 
    )
    
    # extract_per_page_payslip -> format_payslip_output (or END on error)
    workflow.add_conditional_edges(
        "extract_per_page_payslip_global",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "format_payslip_output_global",
            "error": END
        }
    )
    
    # format_payslip_output -> export_to_excel_global (or END on error)
    workflow.add_conditional_edges(
        "format_payslip_output_global",
        lambda state: "error" if state.get("error") else "continue",    
        {
            "continue": "export_to_excel_global",
            "error": END
        }
    )
    # format_payslip_output -> END
    workflow.add_edge("export_to_excel_global", END)




    # AutoClassification PIPELINE EDGES
    # extract_AutoClassification_text -> decision point based on keyword/entity findings
    workflow.add_conditional_edges(
        "extract_AutoClassification_text",
        lambda state: (
            "error" if state.get("error")
            else "format_AutoClassification_response" if state.get("validation_status") in ["complete", "incomplete"]
            else "redact_AutoClassification_pii" if state.get("needs_llm_fallback", False)
            else "format_AutoClassification_response"  # Default fallback
        ),
        {
            "format_AutoClassification_response": "format_AutoClassification_response",  # Direct path (all conditions met or missing entities)
            "redact_AutoClassification_pii": "redact_AutoClassification_pii",  # LLM fallback path (no keywords found)
            "error": END
        }
    )

    # redact_AutoClassification_pii -> classify_AutoClassification_llm
    workflow.add_conditional_edges(
        "redact_AutoClassification_pii",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "classify_AutoClassification_llm",
            "error": END
        }
    )
    # classify_AutoClassification_llm -> unmask_AutoClassification_values
    workflow.add_conditional_edges(
        "classify_AutoClassification_llm",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "unmask_AutoClassification_values",
            "error": END
        }
    )

    # unmask_AutoClassification_values -> format_AutoClassification_response
    workflow.add_conditional_edges(
        "unmask_AutoClassification_values",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "format_AutoClassification_response",
            "error": END
        }
    )

    # format_AutoClassification_response -> END
    workflow.add_edge("format_AutoClassification_response", END)

    # Classification Validation workflow edges
    workflow.add_conditional_edges(
        "extract_classification_text",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "redact_classification_text_pii",
            "error": END
        }
    )

    workflow.add_conditional_edges(
        "redact_classification_text_pii",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "validate_classification_llm",
            "error": END
        }
    )

    workflow.add_conditional_edges(
        "validate_classification_llm",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "unmask_classification_values",
            "error": END
        }
    )

    workflow.add_conditional_edges(
        "unmask_classification_values",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "format_classification_response",
            "error": END
        }
    )

    workflow.add_conditional_edges(
        "format_classification_response",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": END,
            "error": END
        }
    )


    #Generic workflow conditions
    workflow.add_conditional_edges(
        "generic_extract_text",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_redact_pii",
            "error": END
        }
    )

    workflow.add_conditional_edges(
        "generic_redact_pii",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_extract_fields",
            "error": END
        }
    )
    workflow.add_conditional_edges(
        "generic_extract_fields",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_unmask_values",
            "error": END
        }
    )

    workflow.add_conditional_edges(
        "generic_unmask_values",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_format_response",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "generic_format_response",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "export_to_excel_default",
            "error": END
        }
    )
    workflow.add_edge("export_to_excel_default", END)
    
    # ============================================================================
    # DEFAULT EXTRACTION WORKFLOW EDGES (Text-based with document_context)
    # ============================================================================
    workflow.add_conditional_edges(
        "default_extract_text",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "default_redact_pii", "error": END}
    )
    
    workflow.add_conditional_edges(
        "default_redact_pii",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "default_LLM", "error": END}
    )
    
    workflow.add_conditional_edges(
        "default_LLM",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "default_unmask_values", "error": END}
    )
    
    workflow.add_conditional_edges(
        "default_unmask_values",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "default_format_response", "error": END}
    )
    
    workflow.add_conditional_edges(
        "default_format_response",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "export_to_excel_default",
            "error": END
        }
        )
    workflow.add_edge("export_to_excel_default", END)
    
    # ============================================================================
    # GENERIC IMAGE EXTRACTION PIPELINE EDGES (NEW)
    # Flow: OCR → PII Redact → Polygon Map → Mask → Vision LLM → Unredact → Format
    # ============================================================================
    workflow.add_conditional_edges(
        "generic_image_ocr",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_image_pii_redaction",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "generic_image_pii_redaction",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_image_polygon_mapping",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "generic_image_polygon_mapping",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_image_masking",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "generic_image_masking",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_image_vision_extraction",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "generic_image_vision_extraction",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_image_unredaction",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "generic_image_unredaction",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_image_format",
            "error": END
        }
    )
    
    workflow.add_conditional_edges(
        "generic_image_format",
        lambda state: "error" if state.get("error") else "continue",
        {
            "continue": "generic_image_export_to_excel",
            "error": END
        }
        )

    workflow.add_edge("generic_image_export_to_excel", END)
     # ============================================================================
    # Version 2e edges (large-PDF variant of version 2)
    # ============================================================================
    workflow.add_conditional_edges(
        "v2e_extract_text",
        route_after_v2e_extract,
        {
            "fallback_v2": "generic_image_ocr",
            "continue": "v2e_redact_pii",
            "error": END
        }
    )
    workflow.add_conditional_edges(
        "v2e_redact_pii",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2e_locate_pages", "error": END}
    )
    workflow.add_conditional_edges(
        "v2e_locate_pages",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2e_image_extraction", "error": END}
    )
    workflow.add_conditional_edges(
        "v2e_image_extraction",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2e_consolidate", "error": END}
    )
    workflow.add_conditional_edges(
        "v2e_consolidate",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2e_export_to_excel", "error": END}
    )
    workflow.add_edge("v2e_export_to_excel", END)
    
    # ============================================================================
    # VERSION 2a PIPELINE EDGES
    # Flow: ocr -> pii_redact -> polygon_map -> image_mask -> resolve_schema
    #       -> vision_extraction -> unredaction -> format -> export
    # ============================================================================
    workflow.add_conditional_edges(
        "v2a_image_ocr",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2a_pii_redaction", "error": END}
    )
    workflow.add_conditional_edges(
        "v2a_pii_redaction",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2a_polygon_mapping", "error": END}
    )
    workflow.add_conditional_edges(
        "v2a_polygon_mapping",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2a_image_masking", "error": END}
    )
    workflow.add_conditional_edges(
        "v2a_image_masking",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2a_resolve_schema", "error": END}
    )
    workflow.add_conditional_edges(
        "v2a_resolve_schema",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2a_vision_extraction", "error": END}
    )
    workflow.add_conditional_edges(
        "v2a_vision_extraction",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2a_unredaction", "error": END}
    )
    workflow.add_conditional_edges(
        "v2a_unredaction",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2a_format", "error": END}
    )
    workflow.add_conditional_edges(
        "v2a_format",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v2a_export_to_excel", "error": END}
    )
    workflow.add_edge("v2a_export_to_excel", END)
    # ============================================================================
    workflow.add_conditional_edges(
        "v0_extract_text",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v0_redact_pii", "error": END}
    )
    workflow.add_conditional_edges(
        "v0_redact_pii",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v0_resolve_schema", "error": END}
    )
    workflow.add_conditional_edges(
        "v0_resolve_schema",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v0_extract_fields", "error": END}
    )
    workflow.add_conditional_edges(
        "v0_extract_fields",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v0_unmask_values", "error": END}
    )
    workflow.add_conditional_edges(
        "v0_unmask_values",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v0_format_response", "error": END}
    )
    workflow.add_conditional_edges(
        "v0_format_response",
        lambda state: "error" if state.get("error") else "continue",
        {"continue": "v0_export_to_excel", "error": END}
    )
    workflow.add_edge("v0_export_to_excel", END)

    # Compile the graph
    compiled_graph = workflow.compile()
    
    logger.info("Document processing graph compiled successfully")
    return compiled_graph


# Singleton instance for reuse across Lambda invocations
_graph_instance = None


def get_processing_graph():
    """
    Get or create the processing graph instance (singleton pattern).
    
    Returns:
        Compiled LangGraph StateGraph
    """
    global _graph_instance
    if _graph_instance is None:
        _graph_instance = create_processing_graph()
    return _graph_instance
