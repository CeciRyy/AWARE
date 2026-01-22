from msal import PublicClientApplication
import json
import requests
import concurrent.futures
from tqdm import tqdm
import time


class LLMEmbedClient:
    """
    Client for interacting with LLM Embedding APIs using Azure Active Directory (AAD) authentication.
    """
    # Placeholders for sensitive internal configurations
    # It is recommended to manage these via environment variables or a secure config file.
    _DEFAULT_ENDPOINT = 'https://your-api-endpoint.com/api/'
    _SCOPES = ['https://your-resource-scope/.default']
    _API = 'embeddings'

    def __init__(self, endpoint=None):
        """
        Initializes the client with the specified endpoint and MSAL PublicClientApplication.
        """
        # Set base endpoint: priority given to passed argument, then environment default
        base_endpoint = endpoint if endpoint is not None else self._DEFAULT_ENDPOINT
        if not base_endpoint.endswith('/'):
            base_endpoint += '/'
        self._endpoint = base_endpoint + self._API

        # Initialize MSAL PublicClientApplication for AAD authentication.
        # Sensitive Client ID and Tenant ID are replaced with placeholders.
        self._app = PublicClientApplication(
            client_id='YOUR_CLIENT_ID_HERE', 
            authority='https://login.microsoftonline.com/YOUR_TENANT_ID_HERE',
            enable_broker_on_windows=True
        )

    def send_request(self, model_name, request):
        """
        Sends a single embedding request to the API with retry logic.
        """
        # Acquire access token
        token = self._get_token()

        # Populate request headers
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {token}',
            'X-ModelType': model_name
        }

        body = str.encode(json.dumps(request))

        # Retry logic to handle transient network issues or rate limiting
        max_attempts = 10
        for attempt in range(max_attempts):
            try:
                response = requests.post(self._endpoint, data=body, headers=headers)
                try:
                    response.json()['data']
                except Exception as e:
                    # print(f"Error: {e}")
                    # print(f"Retrying ({attempt + 1})...")
                    time.sleep(1)
                    continue
                break
            except Exception as e:
                # print(f"Error: {e}")
                # print(f"Retrying ({attempt + 1})...")
                time.sleep(1)
        return response.json()

    def send_batched_requests(self, model_name, input_texts, batch_size=50):
        """
        Send batched requests to the model, with support for parallel processing.
        """
        # Function to send a batch of requests
        def batch_predict(batch_input_texts):
            batch_requests = [{"input": text} for text in batch_input_texts]
            responses = []
            for request in batch_requests:
                response = self.send_request(model_name, request)
                responses.append(response)
            return responses

        # Define batch size
        responses_list = []

        # Use ThreadPoolExecutor for parallel processing
        with concurrent.futures.ThreadPoolExecutor() as executor:
            # Split input_texts into batches
            batch_start_indices = range(0, len(input_texts), batch_size)
            batches = [input_texts[i:i + batch_size] for i in batch_start_indices]

            # Map each batch to the batch_predict function
            futures = [executor.submit(batch_predict, batch) for batch in batches]

            # Collect results from futures
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
                batch_results = future.result()
                responses_list.extend(batch_results)

        return responses_list

    def _get_token(self):
        accounts = self._app.get_accounts()
        result = None

        if accounts:
            # Assuming the end user chose this one
            chosen = accounts[0]

            # Now let's try to find a token in cache for this account
            result = self._app.acquire_token_silent(LLMEmbedClient._SCOPES, account=chosen)

        if not result:
            result = self._app.acquire_token_interactive(scopes=LLMEmbedClient._SCOPES,
                                                         parent_window_handle=self._app.CONSOLE_WINDOW_HANDLE)

            if 'error' in result:
                raise ValueError(
                    f"Failed to acquire token. Error: {json.dumps(result, indent=4)}"
                )

        return result["access_token"]