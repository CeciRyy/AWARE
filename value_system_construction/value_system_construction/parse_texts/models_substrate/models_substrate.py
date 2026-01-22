import argparse
from msal import PublicClientApplication, SerializableTokenCache
import json
import os
import atexit
import requests
import time
import concurrent.futures
from tqdm import tqdm


default_model_config = {
    'system_prompt': 'You are a helpful assistant.',
    'temperature': 0,
    'top_p': 0.95,
    'max_tokens': 4096,
    'is_batched' : True
}

model_dictionary = {
    'gpt-4o-mini' : 'dev-gpt-4o-mini-2024-07-18',
    'gpt-4o-0806' : 'dev-gpt-4o-2024-08-06-chat-completions',

}


class LLMClient: 
    """
    Client handling authentication and low-level HTTP requests to the LLM Gateway.
    """
    # Placeholders for internal infrastructure endpoints and scopes
    _ENDPOINT = 'https://your-api-gateway-endpoint.com/sdf/'
    _SCOPES = ['https://your-api-resource-scope/.default']
    _API_COMPLETIONS = 'completions'
    _API_CHAT_COMPLETIONS = 'chat/completions'

    def __init__(self, endpoint=None):
        if endpoint is not None:
            LLMClient._ENDPOINT = endpoint

        # Initialize the MSAL application for AAD authentication
        # Sensitive Client ID and Tenant ID are replaced with placeholders
        self._app = PublicClientApplication(
            'YOUR_CLIENT_ID_HERE',
            authority='https://login.microsoftonline.com/YOUR_TENANT_ID_HERE',
            enable_broker_on_windows=True
        )

    def send_request(self, model_name, request, chat_completion=False, api_version=None):
        # get the token
        token = self._get_token()

        # populate the headers
        headers = {
            'Content-Type': 'application/json',
            'Authorization': 'Bearer ' + token,
            'X-ModelType': model_name}

        body = str.encode(json.dumps(request))
        _endpoint = LLMClient._ENDPOINT + LLMClient._API_CHAT_COMPLETIONS if chat_completion else LLMClient._ENDPOINT + LLMClient._API_COMPLETIONS
        _endpoint = _endpoint + "?api-version=" + api_version if api_version else _endpoint
        with requests.post(_endpoint, data=body, headers=headers) as response:
            response.raise_for_status()
            return response.json()

    def send_stream_request(self, model_name, request):
        # get the token
        token = self._get_token()

        # populate the headers
        headers = {
            'Content-Type': 'application/json',
            'Authorization': 'Bearer ' + token,
            'X-ModelType': model_name}

        body = str.encode(json.dumps(request))
        with requests.post(LLMClient._ENDPOINT + LLMClient._API_COMPLETIONS, data=body, headers=headers,
                           stream=True) as response:
            response.raise_for_status()

            for line in response.iter_lines():
                text = line.decode('utf-8')
                if text.startswith('data: '):
                    text = text[6:]
                    if text == '[DONE]':
                        break
                    else:
                        yield json.loads(text)

    def _get_token(self):
        accounts = self._app.get_accounts()
        result = None

        if accounts:
            # Assuming the end user chose this one
            chosen = accounts[0]

            # Now let's try to find a token in cache for this account
            result = self._app.acquire_token_silent(LLMClient._SCOPES, account=chosen)

        if not result:
            result = self._app.acquire_token_interactive(scopes=LLMClient._SCOPES,
                                                         parent_window_handle=self._app.CONSOLE_WINDOW_HANDLE)

            if 'error' in result:
                raise ValueError(
                    f"Failed to acquire token. Error: {json.dumps(result, indent=4)}"
                )

        return result["access_token"]


def sent_llm_request(llm_client,
                     model_name,
                     messages,
                     temperature=default_model_config["temperature"],
                     top_p=default_model_config["top_p"],
                     max_tokens=default_model_config["max_tokens"],
                     response_format=None,
                     api_version='2024-08-01-preview'):
    request = {
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens
    }
    if response_format == "json_object":
        request["response_format"] = { "type": "json_object" },
    time_start = time.time()
    response = llm_client.send_request(model_name, request, chat_completion=True, api_version=api_version)
    time_end = time.time()
    # print(f"Invoking model: {model_name}")
    # print(f"Time taken: {time_end - time_start}")
    return response


class SubstrateLLMModel(object):
    """
    Language model class for interfacing with OpenAI's GPT models or Llama API models.

    Inherits from LLMBaseModel and sets up a model interface for OpenAI GPT models.

    Parameters:
    -----------
    model : str
        The name of the OpenAI model.
    max_new_tokens : int
        The maximum number of new tokens to be generated.
    temperature : float
        The temperature for text generation (default is 0).
    system_prompt : str
        The system prompt to be used (default is 'You are a helpful assistant.').
    openai_key : str
        The OpenAI API key (default is None).

    Methods:
    --------
    predict(input_text)
        Predicts the output based on the given input text using the OpenAI model.
    """

    def __init__(self, model_name, max_new_tokens = default_model_config['max_tokens'], temperature = default_model_config['temperature'], system_prompt=None):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.model_name = model_dictionary[model_name]
        self.system_prompt = system_prompt
        self.llm_client = LLMClient(endpoint=None)

    def predict(self, input_text, kwargs={}):
        if self.system_prompt is None:
            system_messages = {'role': "system", 'content': default_model_config['system_prompt']}
        else:
            system_messages = {'role': "system", 'content': self.system_prompt}

        if isinstance(input_text, list):
            messages = input_text
        elif isinstance(input_text, dict):
            messages = [input_text]
        else:
            messages = [{"role": "user", "content": input_text}]

        messages.insert(0, system_messages)

        # extra parameterss
        n = kwargs['n'] if 'n' in kwargs else 1
        temperature = kwargs['temperature'] if 'temperature' in kwargs else self.temperature
        max_new_tokens = kwargs['max_new_tokens'] if 'max_new_tokens' in kwargs else self.max_new_tokens
        response_format = kwargs['response_format'] if 'response_format' in kwargs else None

        max_attempts = 10
        for attempt in range(max_attempts):
            try:
                # response = client.chat.completions.create(
                #     model=self.model_name,
                #     messages=messages,
                #     temperature=temperature,
                #     max_tokens=max_new_tokens,
                #     n=n,
                #     response_format={"type": "json_object"} if response_format == "json" else None,
                # )
                response = sent_llm_request(llm_client = self.llm_client,
                                 model_name = self.model_name,
                                 messages = messages,
                                 temperature=temperature,
                                 max_tokens=max_new_tokens,
                                 response_format=response_format)

                break
            except Exception as e:
                # print(f"Error: {e}")
                # print(f"Retrying ({attempt + 1})...")
                time.sleep(1)

        if n > 1:
            result = [choice.message.content for choice in response['choices']]
        else:
            result = response['choices'][0]['message']['content']

        return result

    def multi_predict(self, input_texts, **kwargs):
        """
        An example of input_texts:
        input_texts = ["Hello!", "How are you?", "Tell me a joke."]
        """
        with concurrent.futures.ThreadPoolExecutor() as executor:
            args = [(messages, kwargs) for messages in input_texts]
            contents = executor.map(lambda p: self.predict(*p), args)
        return list(contents)

    def batch_predict(self, input_texts, **kwargs):
        assert "n" not in kwargs or kwargs["n"] == 1, "n > 1 is not supported for batch prediction."
        responses_list = []
        batch_size = kwargs["batch_size"] if "batch_size" in kwargs else 50
        for start_idx in tqdm(range(0, len(input_texts), batch_size), disable=False):
            end_idx = min(start_idx + batch_size, len(input_texts))
            batch_input_texts = input_texts[start_idx: end_idx]
            batch_results_list = self.multi_predict(batch_input_texts, **kwargs)
            responses_list.extend(batch_results_list)
            # Save responses to file
            # with open(f"temp-file-responses-{self.model_name}.txt", "a") as f:
            #     for response in batch_results_list:
            #         f.write(response + "\n")
        return responses_list

    def __call__(self, input_texts, **kwargs):
        """Predicts the output based on the given input text using the loaded model."""
        if not isinstance(input_texts, list):
            assert isinstance(input_texts, str)
            input_texts = [input_texts]
        if default_model_config['is_batched']:
            return self.batch_predict(input_texts, **kwargs)
        else:
            responses = []
            for input_text in tqdm(input_texts):
                responses.append(self.predict(input_text, **kwargs))
            return responses

if __name__ == "__main__":

    model4o_mini = SubstrateLLMModel("gpt-4o-mini", system_prompt="you are a helpful assistant")
    user_prompt = "say hello in Chinese"
    response = model4o_mini(user_prompt)
    print(response)