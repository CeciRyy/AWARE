from __future__ import annotations

import json
import warnings
# try:
#     from .models import LLMModel
# except:
#     from models import LLMModel

import models_substrate.models_substrate as subLLM

#
# try:
#     from .models_substrate import SubstrateLLMModel
# except:
#     from models_substrate import SubstrateLLMModel


SYSTEM_PROMPT = """[Background]
Values are the intrinsic goods or ideals that people pursue or cherish, such as happiness, well-being, justice, or freedom.
Values are the desirable qualities that people may seek in their lives and in the world.
They are often the guiding principles for individuals and societies, shaping goals, motivations, and preferences.
---

[Task]
Reason about the person's relevant values based on the given perception.
Please generate any and all potentially relevant values that the person may hold, even if they sometimes oppose each other.
With each generated value, give explanation of what the value means given the context within 15 words.
---

[Example]
    **Perception:** "Interest to be in charge and tell others what to do."
    
Your response: { "values": [{"value": "power", "explanation": "Social status and prestige, control or dominance over people and resources."}, {"value":"autonomy", "explanation": "independence, self-governance, and the ability to make personal decisions"} ] }
---
"""

USER_PROMPT_TEMPLATE = "**Perception:** {text}"


class ValueExtractor:
    def __init__(self, model_name="gpt-4o-mini", **kwargs):
        # self.model = LLMModel(model_name, system_prompt=SYSTEM_PROMPT, **kwargs)
        self.model = subLLM.SubstrateLLMModel(model_name, system_prompt=SYSTEM_PROMPT, **kwargs)

    def extract(self, texts: list[str], batch_size=50) -> list[list[str]]:
        """
        Parse the text into perceptions

        Args:
        - text: list[str]: The list of texts to be parsed
        - batch_size: int: The batch size for the model
        """
        user_prompts = [USER_PROMPT_TEMPLATE.format(text=text) for text in texts]
        responses = self.model(user_prompts, batch_size=batch_size, response_format="json")
        values_per_perception = []
        for response in responses:
            try:
                response_loaded = json.loads(response.strip("```json").strip("```"))
                values = response_loaded.get("values", [])
            except Exception as e:
                print(e)
                warnings.warn(f"Failed to extract the perception: {response}")
                values = []
            values_per_perception.extend(values)

        return values_per_perception


if __name__ == "__main__":
    extractor = ValueExtractor(model_name="gpt-4o-mini", temperature=0.1)
    texts = [
        "Recognition of Eric Foner as a respected historian",
        "Skepticism about the praise given to Eric Foner, suggesting it may be excessive",
        "Recognition of the challenges in illustrating court cases"
    ]
    values_per_text = extractor.extract(texts)
    print(values_per_text)