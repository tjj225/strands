import asyncio
import mlx_lm
from strands import Agent
from strands.models import Model
from typing import Any, Dict, Optional, List

class MacNativeModel(Model):
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.config = {"max_tokens": 500}
        print(f"Loading {model_id} onto Mac GPU...")
        self.model, self.tokenizer = mlx_lm.load(model_id)

    async def stream(self, messages: List[Dict], tool_specs=None, system_prompt=None, **kwargs):
        # 1. Properly extract text from the dictionary-based message list
        formatted_messages = []
        for msg in messages:
            # In Strands, msg['content'] is a list of blocks
            content_text = ""
            for block in msg.get("content", []):
                if "text" in block:
                    content_text += block["text"]
            formatted_messages.append({"role": msg["role"], "content": content_text})

        # 2. Apply the model's chat template (Llama 3.2 headers, etc.)
        prompt = self.tokenizer.apply_chat_template(
            formatted_messages, tokenize=False, add_generation_prompt=True
        )
        
        # 3. YIELD START EVENTS (Required for Strands to register a response)
        yield {"messageStart": {"role": "assistant"}}
        yield {"contentBlockStart": {"start": {}, "index": 0}}
        
        # 4. RUN INFERENCE (In a thread to prevent blocking the async loop)
        response = await asyncio.to_thread(
            mlx_lm.generate,
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=self.config.get("max_tokens", 500),
            verbose=False
        )
        
        # 5. YIELD THE DATA (This populates the 'text' property of the result)
        yield {"contentBlockDelta": {"delta": {"text": str(response)}, "index": 0}}
        
        # 6. YIELD STOP EVENTS
        yield {"contentBlockStop": {"index": 0}}
        yield {"messageStop": {"stopReason": "end_turn"}}

    # Required Strands Boilerplate
    def get_config(self) -> Dict[str, Any]: return {"model_id": self.model_id}
    def update_config(self, config: Dict[str, Any]): self.config.update(config)
    def structured_output(self, *args, **kwargs): raise NotImplementedError()

# --- Execution ---
# Using a small, fast model for testing
model_path = "mlx-community/Llama-3.2-3B-Instruct-4bit"
native_model = MacNativeModel(model_id=model_path)
agent = Agent(model=native_model)

print("--- [Agent Prompting] ---")
result = agent("List three top features of a Mac in three words.")

# Final check to see the response
print(f"\nAI Response: {result}")
