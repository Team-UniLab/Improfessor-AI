import os
import io
import logging
import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from typing import Optional
from vllm import AsyncLLMEngine, AsyncEngineArgs, SamplingParams

from parser.extract_text import extract_text
from parser.extract_keys import KeyExtractor
from processor.prompt import build_prompt
from processor.process import generate_exam_chat, initialize_tokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Set environment variable for V1 engine
os.environ["VLLM_USE_V1"] = "1"

# Global instances
llm_engine = None
key_extractor = KeyExtractor()
executor = ThreadPoolExecutor(max_workers=8)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cleanup resources"""
    global llm_engine
    
    logger.info("Loading AsyncLLMEngine...")
    model_path = os.getenv("MODEL_PATH", "./model")
    
    try:
        # Initialize tokenizer
        initialize_tokenizer(model_path)
        
        # Configure AsyncEngineArgs
        engine_args = AsyncEngineArgs(
            model=model_path,
            tensor_parallel_size=1,
            dtype="bfloat16",
            gpu_memory_utilization=0.8,
            trust_remote_code=True,
            enforce_eager=True,
            max_model_len=8192
        )
        
        # Create AsyncLLMEngine
        llm_engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info("AsyncLLMEngine loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load AsyncLLMEngine: {e}")
        raise
    
    yield
    
    # Cleanup
    executor.shutdown(wait=True)
    logger.info("Shutting down...")


# Initialize FastAPI app
app = FastAPI(
    title="Exam Generation API",
    description="Generate exam problems from PDF using AsyncLLMEngine",
    version="1.0.0",
    lifespan=lifespan
)


# Response models
class ExamGenerationResponse(BaseModel):
    success: bool
    message: str
    result: Optional[str] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    service: str
    model_loaded: bool


# Async helper functions for CPU-bound tasks
async def extract_text_async(pdf_file):
    """Extract text from PDF asynchronously"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(executor, extract_text, pdf_file)


async def extract_keywords_async(text: str, topN: int):
    """Extract keywords asynchronously"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        executor,
        key_extractor.extract_keywords,
        text,
        topN
    )


async def extract_keyphrases_async(text: str, topN: int):
    """Extract keyphrases asynchronously"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        executor,
        key_extractor.extract_keyphrases,
        text,
        topN
    )


# API endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        service="exam-generation-api",
        model_loaded=llm_engine is not None
    )


@app.post("/generate", response_model=ExamGenerationResponse)
async def generate_exams(
    file: UploadFile = File(..., description="Lecture PDF (Required)"),
    reference_file: Optional[UploadFile] = File(None, description="Reference PDF (Optional)"),
    max_tokens: Optional[int] = 8192,
    top_p: Optional[float] = 0.95,
    top_k: Optional[int] = 64,
    num_keywords: Optional[int] = 15,
    num_keyphrases: Optional[int] = 30,
    num_ref_keywords: Optional[int] = 15,
    num_ref_keyphrases: Optional[int] = 10
):
    """Generate exam problems from uploaded PDF files - supports concurrent requests"""
    try:
        logger.info(f"[NEW REQUEST] Received lecture PDF: {file.filename}")
        
        # Validate lecture file
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Only PDF files are accepted")
        
        # Read lecture PDF
        lecture_pdf_content = await file.read()
        lecture_pdf_file = io.BytesIO(lecture_pdf_content)
        logger.info(f"Lecture PDF loaded: {len(lecture_pdf_content)} bytes")
        
        # Extract text from lecture PDF
        logger.info("Extracting text from lecture PDF...")
        try:
            lecture_text = await extract_text_async(lecture_pdf_file)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"Lecture PDF error: {str(e)}")
        
        if not lecture_text or len(lecture_text.strip()) < 100:
            raise HTTPException(status_code=400, detail="Insufficient text from lecture PDF")
        
        logger.info(f"Extracted {len(lecture_text)} characters from lecture PDF")
        
        # Extract keywords and keyphrases concurrently
        logger.info("Extracting keywords and keyphrases...")
        lecture_keywords_task = extract_keywords_async(lecture_text, num_keywords)
        lecture_keyphrases_task = extract_keyphrases_async(lecture_text, num_keyphrases)
        
        # Process reference file if provided
        ref_keywords = None
        ref_keyphrases = None
        
        if reference_file:
            logger.info(f"Processing reference PDF: {reference_file.filename}")
            
            if not reference_file.filename.endswith('.pdf'):
                raise HTTPException(status_code=400, detail="Invalid reference file type")
            
            ref_pdf_content = await reference_file.read()
            ref_pdf_file = io.BytesIO(ref_pdf_content)
            
            logger.info("Extracting text from reference PDF...")
            try:
                ref_text = await extract_text_async(ref_pdf_file)
            except ValueError as e:
                logger.warning(f"Failed to extract text from reference PDF: {e}")
                ref_text = None
            
            if ref_text and len(ref_text.strip()) >= 100:
                logger.info(f"Extracted {len(ref_text)} characters from reference PDF")
                
                ref_keywords_task = extract_keywords_async(ref_text, num_ref_keywords)
                ref_keyphrases_task = extract_keyphrases_async(ref_text, num_ref_keyphrases)
                
                # Wait for all extraction tasks
                (lecture_keywords, lecture_keyphrases,
                 ref_keywords, ref_keyphrases) = await asyncio.gather(
                    lecture_keywords_task,
                    lecture_keyphrases_task,
                    ref_keywords_task,
                    ref_keyphrases_task
                )
            else:
                lecture_keywords, lecture_keyphrases = await asyncio.gather(
                    lecture_keywords_task,
                    lecture_keyphrases_task
                )
        else:
            lecture_keywords, lecture_keyphrases = await asyncio.gather(
                lecture_keywords_task,
                lecture_keyphrases_task
            )
        
        logger.info(f"Extracted {len(lecture_keywords)} keywords, {len(lecture_keyphrases)} keyphrases")
        
        # Build prompt
        logger.info("Building prompt...")
        prompt = build_prompt(
            keys=lecture_keywords,
            phrs=lecture_keyphrases,
            ref_keys=ref_keywords,
            ref_phrs=ref_keyphrases
        )
        
        # Configure sampling parameters
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            top_p=top_p,
            top_k=top_k,
            stop=["</problems>"],
            include_stop_str_in_output=True,
        )
        
        # Generate exam with AsyncEngine
        logger.info("Generating exam...")
        if llm_engine is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        generated_output = await generate_exam_chat(
            engine=llm_engine,
            prompt=prompt,
            sampling_params=sampling_params
        )
        
        if not generated_output or len(generated_output.strip()) == 0:
            raise ValueError("Model returned empty output")
        
        logger.info(f"Generated output: {len(generated_output)} characters")
        
        return ExamGenerationResponse(
            success=True,
            message="Exam generated successfully",
            result=generated_output
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        return ExamGenerationResponse(
            success=False,
            message="Failed to generate exam",
            error=str(e)
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
