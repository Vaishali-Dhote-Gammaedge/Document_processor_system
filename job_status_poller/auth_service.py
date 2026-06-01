"""
Authentication Service for Job status poller Lambda
Project: Olympus
Owner: Deepak Kumar Singh

Handles JWT validation, MS Graph API verification, and token caching.
"""

import os
import json
import time
import hashlib
from datetime import datetime
from typing import Dict, Any, Optional, Tuple, List
import traceback
import boto3
import requests
import jwt
from jwt.algorithms import RSAAlgorithm
from jwt import (
    InvalidIssuerError,
    ExpiredSignatureError,
    ImmatureSignatureError,
    InvalidAudienceError,
    InvalidSignatureError,
    DecodeError,
)
from botocore.exceptions import ClientError
from aws_lambda_powertools import Logger
from boto3.dynamodb.conditions import Key
# Initialize Logger
logger = Logger(service="auth-service", child=True)

# AWS Clients
dynamodb = boto3.resource('dynamodb')

# Environment Variables
ALLOWED_CLIENTS_TABLE = os.environ.get('ALLOWED_CLIENT_ID_TABLE_NAME')
TOKEN_CACHE_TABLE = os.environ.get('TOKEN_CACHE_TABLE')
AZURE_AUTH_CLIENT_ID = os.environ.get('AZURE_AUTH_CLIENT_ID')  # Your App Registration Client ID
REQUIRED_PERMISSIONS = os.environ.get("REQUIRED_PERMISSIONS", "").split(",") if os.environ.get("REQUIRED_PERMISSIONS") else []
AZURE_TENANT_ID = os.environ.get('AZURE_TENANT_ID')
if not AZURE_TENANT_ID:
    raise ValueError("AZURE_TENANT_ID environment variable is required")

# DynamoDB Table
token_cache_table = dynamodb.Table(TOKEN_CACHE_TABLE) if TOKEN_CACHE_TABLE else None


class AuthenticationError(Exception):
    """Custom exception for authentication failures"""
    pass


def extract_bearer_token(event: Dict[str, Any]) -> Optional[str]:
    """
    Extract Bearer token from Authorization header
    
    Args:
        event: Lambda event object
    
    Returns:
        JWT token string or None
    """
    headers = event.get('headers', {})
    
    # Check case-insensitive headers
    auth_header = None
    for key, value in headers.items():
        if key.lower() == 'authorization':
            auth_header = value
            break
    
    if not auth_header:
        logger.warning("No Authorization header found")
        return None
    
    # Extract Bearer token
    parts = auth_header.split()
    if len(parts) != 2 or parts[0].lower() != 'bearer':
        logger.warning("Invalid Authorization header format", extra={"header": auth_header})
        return None
    
    logger.debug("Bearer token extracted successfully")
    return parts[1]


def hash_token(token: str) -> str:
    """
    Generate SHA256 hash of token for storage
    
    Args:
        token: JWT token string
    
    Returns:
        Hex string of SHA256 hash
    """
    return hashlib.sha256(token.encode('utf-8')).hexdigest()


def get_cached_token(user_id: str, token: str) -> Optional[Dict[str, Any]]:
    """
    Check if token is cached and valid
    
    Args:
        user_id: Azure AD user ID
        token: JWT token string
    
    Returns:
        Cached token data if valid, None otherwise
    """
    if not token_cache_table:
        logger.warning("Token cache table not configured")
        return None
    
    try:
        token_hash = hash_token(token)
        
        response = token_cache_table.get_item(Key={'user_id': user_id})
        
        if 'Item' not in response:
            logger.info("Token not in cache", extra={"user_id": user_id})
            return None
        
        item = response['Item']
        
        # Verify token hash matches
        if item.get('token_hash') != token_hash:
            logger.info("Token hash mismatch", extra={"user_id": user_id})
            return None
        
        # Verify not expired
        expires_at = item.get('expires_at')
        if expires_at:
            expiry_time = datetime.fromisoformat(expires_at.replace('Z', '+00:00'))
            if datetime.utcnow() >= expiry_time:
                logger.info("Cached token expired", extra={"user_id": user_id})
                return None
        
        # Check verified status
        if not item.get('verified', False):
            logger.info("Cached token not verified", extra={"user_id": user_id})
            return None
        
        logger.info("Token cache hit", extra={"user_id": user_id, "email": item.get('email')})
        return item
        
    except ClientError as e:
        logger.error("DynamoDB error checking cache", extra={"error": str(e)})
        return None
    except Exception as e:
        logger.error("Unexpected error checking cache", extra={"error": str(e)})
        return None


def cache_token(user_id: str, token: str, email: str, expires_at: str, verified: bool) -> bool:
    """
    Cache validated token in DynamoDB
    
    Args:
        user_id: Azure AD user ID
        token: JWT token string
        email: User email address
        expires_at: ISO 8601 expiry timestamp
        verified: Verification status from MS Graph
    
    Returns:
        True if cached successfully
    """
    if not token_cache_table:
        logger.warning("Token cache table not configured")
        return False
    
    try:
        token_hash = hash_token(token)
        now = datetime.utcnow().isoformat() + 'Z'
        
        # Calculate TTL (DynamoDB auto-deletes when token expires)
        expiry_time = datetime.fromisoformat(expires_at.replace('Z', '+00:00'))
        ttl = int(expiry_time.timestamp())
        
        item = {
            'user_id': user_id,
            'token_hash': token_hash,
            'email': email,
            'verified': verified,
            'expires_at': expires_at,
            'verified_at': now,
            'ttl': ttl
        }
        
        token_cache_table.put_item(Item=item)
        
        logger.info("Token cached successfully", extra={"user_id": user_id, "email": email})
        return True
        
    except ClientError as e:
        logger.error("DynamoDB error caching token", extra={"error": str(e)})
        return False
    except Exception as e:
        logger.error("Unexpected error caching token", extra={"error": str(e)})
        return False

# ===== (APPID VALIDATION) ==========================

def validate_app_id(payload: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    app_id = payload.get("appid")

    if not app_id:
        logger.warning("JWT payload missing 'appid' claim")
        return False, "Unauthorized: token does not contain an 'appid' claim"

    if not ALLOWED_CLIENTS_TABLE:
        logger.error("ALLOWED_CLIENTS_TABLE not configured")
        raise AuthenticationError("Authorization configuration missing")

    try:
        table = dynamodb.Table(ALLOWED_CLIENTS_TABLE)
        
        # directly check if client_id exists as a record
        response = table.query(
            KeyConditionExpression=Key("client_id").eq(app_id)
        )

        if not response.get("Items"):
            logger.warning("Unauthorized application", extra={"appid": app_id})
            return False, "Unauthorized: application is not permitted to access this API"

        logger.info("Application authorized", extra={"appid": app_id})
        return True, None

    except ClientError as e:
        logger.error("DynamoDB error validating app ID", extra={"error": str(e)})
        raise AuthenticationError("Authorization lookup failed")
    except Exception as e:
        logger.error("Unexpected error validating app ID", extra={"error": str(e)})
        raise AuthenticationError("Authorization lookup failed")
    
def get_azure_ad_keys() -> list:
    """
    Fetch JWKS keys from Azure AD
    
    Returns:
        List of public keys
    """
    jwks_url = f'https://login.microsoftonline.com/{AZURE_TENANT_ID}/discovery/v2.0/keys'
    
    try:
        logger.debug("Fetching Azure AD keys", extra={"url": jwks_url})
        response = requests.get(jwks_url, timeout=5)
        response.raise_for_status()
        jwks = response.json()
        keys = jwks.get('keys', [])
        logger.debug("Successfully fetched Azure AD keys", extra={"key_count": len(keys)})
        return keys
    except requests.RequestException as e:
        logger.error("Failed to fetch Azure AD keys", extra={"error": str(e), "url": jwks_url})

def validate_jwt_signature(token: str, verify_audience: bool = True) -> Dict[str, Any]:
    """
    Validate JWT signature and decode payload
    
    Args:
        token: JWT token string
        verify_audience: Whether to verify audience claim
    
    Returns:
        Decoded JWT payload
    
    Raises:
        AuthenticationError: If validation fails
    """
    try:
        logger.debug("Starting JWT signature validation")
        
        # Get Azure AD public keys
        jwks = get_azure_ad_keys()
        
        # Get unverified header to find kid
        unverified_header = jwt.get_unverified_header(token)
        kid = unverified_header.get('kid')
        
        if not kid:
            logger.error("No kid found in JWT header")
            raise AuthenticationError("No kid in JWT header")
        
        logger.debug("JWT kid extracted", extra={"kid": kid})
        
        # Find matching public key
        rsa_key = None
        for key in jwks:
            if key.get('kid') == kid:
                rsa_key = RSAAlgorithm.from_jwk(json.dumps(key))
                break
        
        if not rsa_key:
            logger.error("No matching public key found for kid", extra={"kid": kid})
            raise AuthenticationError("No matching public key found")
        
        logger.debug("Found matching public key")
        
        # Decode and verify JWT
        jwt_options = {
            'verify_signature': True,
            'verify_exp': True,
            'verify_nbf': True,
            'verify_iat': True,
            'verify_aud': verify_audience,
            'verify_iss': True,
        }
        
        # Prepare decode parameters
        decode_params = {
            'jwt': token,
            'key': rsa_key,
            'algorithms': ['RS256'],
            'options': jwt_options,
            'issuer': [
                f'https://sts.windows.net/{AZURE_TENANT_ID}/',
                f'https://sts.windows.net/{AZURE_TENANT_ID}',
                f'https://login.microsoftonline.com/{AZURE_TENANT_ID}/v2.0',
            ],
        }
        
        # Add audience if verification is enabled and client ID is configured
        if verify_audience and AZURE_AUTH_CLIENT_ID:
            decode_params['audience'] = [
                AZURE_AUTH_CLIENT_ID,
                f'api://{AZURE_AUTH_CLIENT_ID}',
            ]
            logger.debug("Audience verification enabled")
        
        payload = jwt.decode(**decode_params)
        logger.info("Verify_audience: %s", verify_audience)
        logger.info("AZURE_AUTH_CLIENT_ID: %s", AZURE_AUTH_CLIENT_ID)
        logger.info("JWT signature validated successfully", extra={
            "user": payload.get('upn') or payload.get('email'),
            "issuer": payload.get('iss')
        })
        
        return payload
        
    except (InvalidIssuerError, ExpiredSignatureError, ImmatureSignatureError,
            InvalidAudienceError, InvalidSignatureError, DecodeError) as e:
        logger.warning("JWT validation failed", extra={"error": str(e), "error_type": type(e).__name__})
        raise AuthenticationError(f"JWT validation failed: {str(e)}")
    except AuthenticationError:
        raise
    except Exception as e:
        logger.error("Unexpected JWT validation error", extra={"error": str(e), "error_type": type(e).__name__})
        raise AuthenticationError(f"JWT validation error: {str(e)}")



def validate_token_permissions(payload: Dict[str, Any], required_permissions: list = None) -> Tuple[bool, Optional[str]]:
    """
    Validate that the token contains required permissions/roles
    
    Args:
        payload: Decoded JWT payload
        required_permissions: List of required permission strings
    
    Returns:
        Tuple of (is_valid, error_message)
    """
    if required_permissions is None:
        required_permissions = REQUIRED_PERMISSIONS

    # Normalize required permissions (lower + strip)
    required_permissions = [
        p.strip().lower()
        for p in required_permissions
        if p and p.strip()
    ]

    # Check for roles in token (App Roles assigned to user)
    token_roles = [
        r.strip().lower()
        for r in payload.get('roles', [])
        if isinstance(r, str)
    ]

    # Check for scopes (delegated permissions)
    token_scopes = []
    if 'scp' in payload:
        token_scopes = [
            s.strip().lower()
            for s in payload.get('scp', '').split(' ')
            if s.strip()
        ]

    # Combine roles and scopes
    all_permissions = set(token_roles + token_scopes)

    logger.info("Token permissions", extra={
        "roles": token_roles,
        "scopes": token_scopes,
        "combined": list(all_permissions)
    })

    required_set = set(required_permissions)
    
    if not required_set.intersection(all_permissions):
        missing = list(required_set)
        error_msg = f"Missing required permissions. Required: {missing}, Found: {list(all_permissions)}"
        logger.warning("Permission validation failed", extra={
            "required": missing,
            "found": list(all_permissions)
        })
        return False, error_msg
    
    logger.info("Permission validation successful", extra={
        "required": list(required_set),
        "granted": list(all_permissions)
    })
    
    return True, None


def verify_user_with_ms_graph(token: str, user_email: str) -> bool:
    """
    Verify user exists in Azure AD via MS Graph API
    
    Args:
        token: JWT access token
        user_email: User email address
    
    Returns:
        True if user is verified
    """
    graph_url = f"https://graph.microsoft.com/v1.0/users/{user_email}"
    headers = {
        'Authorization': f'Bearer {token}',
        'Content-Type': 'application/json'
    }
    
    try:
        response = requests.get(graph_url, headers=headers, timeout=5)
        
        if response.status_code == 200:
            user_data = response.json()
            logger.info("MS Graph verification successful", extra={
                "email": user_email,
                "display_name": user_data.get('displayName')
            })
            return True
        elif response.status_code == 404:
            logger.warning("User not found in Azure AD", extra={"email": user_email})
            return False
        else:
            logger.warning("MS Graph API error", extra={
                "status": response.status_code,
                "error": response.text
            })
            return False
            
    except requests.RequestException as e:
        logger.error("MS Graph API request failed", extra={"error": str(e)})
        return False


def authenticate_request_old(event: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Authenticate API request with JWT token
    
    Args:
        event: Lambda event object
    
    Returns:
        Tuple of (is_authenticated, user_info, error_message)
        - is_authenticated: True if authenticated
        - user_info: Dict with user_id, email, token
        - error_message: Error description if authentication failed
    """
    try:
        logger.debug("Starting legacy authentication request")
        
        # Extract Bearer token
        token = extract_bearer_token(event)
        if not token:
            return False, None, "Missing or invalid Authorization header"
        
        # Validate JWT signature and decode
        payload = validate_jwt_signature(token)
        
        # Extract user info
        user_id = payload.get('upn').split('@')[0].lower()  # Azure AD Object ID
        email = payload.get('upn')
        expires_at = datetime.fromtimestamp(payload.get('exp')).isoformat() + 'Z'
        
        if not user_id or not email:
            return False, None, "Invalid JWT payload: missing user_id or email"
        
        # Check token cache
        cached_token = get_cached_token(user_id, token)
        if cached_token:
            logger.info("Using cached authentication", extra={"user_id": user_id})
            return True, {
                'user_id': user_id,
                'email': email,
                'token': token,
                'verified': True
            }, None
        
        # Cache miss - verify with MS Graph API
        logger.info("Cache miss - verifying with MS Graph", extra={"user_id": user_id})
        verified = verify_user_with_ms_graph(token, email)
        
        # Cache the result
        cache_token(user_id, token, email, expires_at, verified)
        
        if not verified:
            return False, None, "User verification failed with MS Graph API"
        
        return True, {
            'user_id': user_id,
            'email': email,
            'token': token,
            'verified': True
        }, None
        
    except AuthenticationError as e:
        logger.warning("Authentication failed", extra={"error": str(e)})
        return False, None, str(e)
    except Exception as e:
        logger.error("Unexpected authentication error", extra={"error": str(e), "error_type": type(e).__name__})
        return False, None, f"Authentication error: {str(e)}"


def authenticate_request(event: Dict[str, Any], required_permissions: list = None) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Authenticate API request with JWT token and validate permissions
    
    Args:
        event: Lambda event object
        required_permissions: List of required permissions (overrides env var)
    
    Returns:
        Tuple of (is_authenticated, user_info, error_message)
        - is_authenticated: True if authenticated
        - user_info: Dict with user_id, email, token, roles, permissions
        - error_message: Error description if authentication failed
    """
    try:
        logger.debug("Starting authentication request")
        
        # Extract Bearer token
        token = extract_bearer_token(event)
        if not token:
            logger.warning("Authentication failed: Missing or invalid Authorization header")
            return False, None, "Missing or invalid Authorization header"
        
        # Validate JWT signature and decode
        payload = validate_jwt_signature(token, verify_audience=True)
        logger.debug("JWT payload received")
        
        if not payload:
            logger.error("Invalid Token: no payload parsed")
            return False, None, "Invalid JWT payload: Token validation failed"
        
        # Validate appid against DynamoDB allowed client IDs
        app_id_valid, app_id_error = validate_app_id(payload)
        if not app_id_valid:
            return False, None, app_id_error
       
        # Validate token permissions
        permissions_valid, permission_error = validate_token_permissions(payload, required_permissions)
        if not permissions_valid:
            logger.warning("Permission validation failed", extra={"error": permission_error})
            return False, None, permission_error
        
        # Extract user info
        user_id = payload.get('oid') or payload.get('sub', '')  # Azure AD Object ID
        email = payload.get('upn') or payload.get('email', '')
        name = payload.get('name', '')
        app_id = payload.get('appid', '') 
        roles = payload.get('roles', [])
        scopes = payload.get('scp', '').split(' ') if 'scp' in payload else []
        
        logger.info("Authentication successful", extra={
            "user_id": user_id,
            "email": email,
            "appid": app_id,
            "roles_count": len(roles)
        })
        
        return True, {
            'user_id': user_id,
            'email': email,
            'name': name,
            'appid': app_id,  
            'token': token,
            'roles': roles,
            'scopes': scopes,
            'permissions': list(set(roles + scopes)),
            'verified': True
        }, None
        
    except AuthenticationError as e:
        logger.warning("Authentication failed", extra={"error": str(e)})
        return False, None, str(e)
    except Exception as e:
        logger.error("Unexpected authentication error", extra={"error": str(e), "error_type": type(e).__name__})
        return False, None, f"Authentication error: {str(e)}"