# LLM Inference Client: Implementation & Replication Guide

This folder contains the Python implementation used for Large Language Model (LLM) inference and embedding generation. T

## 1. Security & Sanitization Notice

In compliance with institutional security policies and privacy standards, this code has been **sanitized** for public release:
* **Authentication Identifiers**: Specific `Client ID` and `Tenant ID` values have been replaced with placeholders (`YOUR_CLIENT_ID_HERE` and `YOUR_TENANT_ID_HERE`).
* **API Endpoints**: Internal server addresses (originally pointing to private Microsoft/Bing infrastructure) have been replaced with generic URL placeholders.
* **Resource Scopes**: Internal service scopes have been redacted to prevent exposure of private cloud infrastructure.

**Note**: To execute this code, users must provide their own valid API endpoints and Azure Active Directory (AAD) credentials.

## 2. Prerequisites & Dependencies

The scripts are compatible with **Python 3.8+**. The following third-party libraries are required:

| Library | Purpose |
| :--- | :--- |
| `msal` | Microsoft Authentication Library for OAuth2 token management. |
| `requests` | For handling HTTP POST requests to the LLM gateway. |
| `tqdm` | Provides progress bars for batch processing operations. |

### Installation
You can install all dependencies via pip:
```bash
pip install msal requests tqdm