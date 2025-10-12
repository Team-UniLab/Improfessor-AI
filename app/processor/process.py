import asyncio
import logging
from vllm import AsyncLLMEngine, SamplingParams
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

_tokenizer = None


def initialize_tokenizer(model_path: str):
    """Initialize tokenizer once at startup"""
    global _tokenizer
    if _tokenizer is None:
        logger.info(f"Loading tokenizer from {model_path}")
        _tokenizer = AutoTokenizer.from_pretrained(model_path)
        logger.info("Tokenizer loaded successfully")
    return _tokenizer


async def generate_exam_chat(
    engine: AsyncLLMEngine,
    prompt: str,
    sampling_params: SamplingParams,
) -> str:
    """
    Generate exam using chat format with AsyncLLMEngine
    Multiple requests can be processed concurrently
    """
    global _tokenizer
    
    if _tokenizer is None:
        raise RuntimeError("Tokenizer not initialized")
    
    # Build chat messages
    messages = [{"role": "user", "content": prompt}]
    
    # Apply chat template
    try:
        formatted_prompt = _tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    except Exception as e:
        logger.error(f"Failed to apply chat template: {e}")
        raise
    
    # Generate unique request ID
    request_id = f"exam-{id(asyncio.current_task())}"
    
    logger.info(f"Starting generation for {request_id}")
    
    # Async generation
    results_generator = engine.generate(
        prompt=formatted_prompt,
        sampling_params=sampling_params,
        request_id=request_id
    )
    
    # Collect final output
    final_output = ""
    async for request_output in results_generator:
        if request_output.finished:
            final_output = request_output.outputs[0].text
            break
    
    logger.info(f"Finished generation for {request_id}, output length: {len(final_output)}")
    return final_output