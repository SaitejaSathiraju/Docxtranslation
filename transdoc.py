import re
import argparse
from docx import Document
import requests
import logging
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException
import os
import sys

# Logging configuration (must be before any logger usage)
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Try to import IndicTransToolkit for NMT
# Note: Make sure PyTorch with CUDA is installed in the same Python environment
try:
    import torch
    # Check CUDA availability first (but don't fail if not available)
    try:
        if torch.cuda.is_available():
            logger.info(f"PyTorch CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning("PyTorch CUDA not available - NMT will use CPU (slower). Install PyTorch with CUDA for GPU acceleration.")
    except:
        logger.warning("Could not check CUDA availability")
    
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    
    # Try to add IndicTransToolkit to path if it exists locally
    _indictrans_path = os.path.join(os.path.dirname(__file__), 'IndicTransToolkit')
    if os.path.exists(_indictrans_path) and _indictrans_path not in sys.path:
        sys.path.insert(0, _indictrans_path)
    
    from IndicTransToolkit import IndicProcessor
    INDIC_TRANS_AVAILABLE = True
    logger.info("IndicTransToolkit is available - NMT translation enabled")
except ImportError as e:
    INDIC_TRANS_AVAILABLE = False
    logger.warning(f"IndicTransToolkit not available: {e}. Will use Ollama/Google only.")

# Global variables for NMT model (loaded once)
_nmt_model = None
_nmt_tokenizer = None
_nmt_processor = None
_nmt_device = None

# Configuration: Enable/disable NMT (can be set via environment variable)
# To disable NMT completely: set USE_NMT=false (e.g., export USE_NMT=false or set USE_NMT=false)
# To adjust timeout: set NMT_TIMEOUT=30 (default is 60 seconds per batch on GPU, 15 on CPU)
USE_NMT = os.environ.get('USE_NMT', 'true').lower() == 'true'
# Timeout will be set dynamically when model loads (60s for GPU, 15s for CPU)
NMT_TIMEOUT_SECONDS = int(os.environ.get('NMT_TIMEOUT', '60'))  # Default 60, will adjust based on device

file_handler = logging.FileHandler('translation_debug.log', 'w', 'utf-8')
console_handler = logging.StreamHandler()

file_handler.setLevel(logging.DEBUG)
console_handler.setLevel(logging.INFO)  # Output to console

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

logger.addHandler(file_handler)
logger.addHandler(console_handler)

def clean_translation_output(text, src_lang, target_lang):
    """
    Removes any prompt instructions or metadata that might have leaked into the translation output.
    """
    import re
    
    # Remove common prompt markers and instructions (more aggressive)
    patterns_to_remove = [
        r'తెలుగులో అనువాదం.*?(\n\n|\Z)',
        r'భాష అనువాద.*?(\n\n|\Z)',
        r'ఇండిక్ భాషల.*?(\n\n|\Z)',
        r'INDIC LANGUAGE TRANSLATION REQUIREMENTS.*?(\n\n|\Z)',
        r'CRITICAL REQUIREMENTS.*?(\n\n|\Z)',
        r'IMPORTANT TERMINOLOGY.*?(\n\n|\Z)',
        r'PREVIOUS CONTEXT.*?(\n\n|\Z)',
        r'=== TEXT TO TRANSLATE.*?===',
        r'=== END OF TEXT TO TRANSLATE ===',
        r'=== MACHINE TRANSLATED TEXT.*?===',
        r'=== END ===',
        r'TEXT TO TRANSLATE:',
        r'Provide ONLY.*',
        r'Output ONLY.*',
        r'CRITICAL:.*',
        r'Do NOT include:.*',
        r'ONLY output.*',
        r'OUTPUT REQUIREMENTS:.*',
        r'English ↔ Telugu.*',
        r'English → Telugu.*',
        r'1\.\s+TRANSLATE.*',
        r'1\.\s+Maintain.*',
        r'2\.\s+NO MIXED.*',
        r'2\.\s+For English.*',
        r'3\.\s+For Telugu.*',
        r'4\.\s+PROPER NOUNS.*',
        r'4\.\s+సమగ్ర.*',
        r'5\.\s+DATES & NUMBERS.*',
        r'5\.\s+తేదీలు.*',
        r'6\.\s+TECHNICAL TERMS.*',
        r'6\.\s+సమగ్ర.*',
        r'7\.\s+MAINTAIN CONTEXT.*',
        r'8\.\s+PRESERVE FORMATTING.*',
        r'9\.\s+MIXED CONTENT.*',
        r'10\.\s+CONSISTENCY.*',
        r'11\.\s+LANGUAGE CONSISTENCY.*',
        r'11\.\s+FINAL CHECK.*',
        r'12\.\s+If you see.*',
        r'13\.\s+.*',
        r'14\.\s+.*',
        r'15\.\s+.*',
        r'16\.\s+.*',
        r'17\.\s+.*',
        r'18\.\s+.*',
        r'19\.\s+.*',
        r'20\.\s+.*',
        r'- \'Director\'.*',
        r'- \'Department\'.*',
        r'- \'Translation\'.*',
        r'- \'Document\'.*',
        r'- \'Requirement\'.*',
        r'- \'Project\'.*',
        r'- \'Module\'.*',
        r'- \'System\'.*',
        r'- \'Development\'.*',
        r'- \'Implementation\'.*',
        r'- \'Validation\'.*',
        r'- \'Research\'.*',
        r'- \'Enhancement\'.*',
        r'- \'Integration\'.*',
        r'- \'Workflow\'.*',
        r'- \'Proof of Concept\'.*',
        r'- \'User Interface\'.*',
        r'- \'Data\'.*',
        r'- \'Source\'.*',
        r'- \'Target\'.*',
    ]
    
    cleaned_text = text
    for pattern in patterns_to_remove:
        cleaned_text = re.sub(pattern, '', cleaned_text, flags=re.IGNORECASE | re.DOTALL | re.MULTILINE)
    
    # Remove lines that are clearly instructions (contain keywords)
    instruction_keywords = [
        'INDIC LANGUAGE', 'CRITICAL REQUIREMENTS', 'IMPORTANT TERMINOLOGY',
        'PREVIOUS CONTEXT', 'TEXT TO TRANSLATE', 'Provide ONLY', 'Output ONLY',
        'Do NOT include', 'ONLY output', 'English ↔', 'Maintain CONSISTENT',
        'Use formal', 'PROPER NOUNS', 'DATES & NUMBERS', 'TECHNICAL TERMS',
        'MAINTAIN CONTEXT', 'PRESERVE FORMATTING', 'MIXED CONTENT',
        'CONSISTENCY IS CRITICAL', 'LANGUAGE CONSISTENCY', 'OUTPUT REQUIREMENTS',
        'FINAL CHECK', 'TRANSLATE EVERY WORD', 'NO MIXED LANGUAGE',
        # Telugu instruction patterns (more comprehensive)
        'తెలుగులో అనువాదం', 'భాష అనువాద', 'ఇండిక్ భాషల', 'అనువాద అవసరాలు',
        'మొత్తం పత్రంలో', 'అధికారిక', 'ప్రామాణిక', 'సాధారణమైన', 'ఉపయోగించండి',
        'అనువదించడం', 'భాష మిశ్రమంగా', 'పూర్తిగా', 'సమగ్ర', 'సముదాయనామాలు',
        'తేదీలు & సంఖ్యలు', 'భాష శైలి', 'పదబంధాలు', 'విభజన', 'ఉపయోగించే',
        'వివిధ భాషలు', 'సమగ్రత', 'భాష సమగ్రత', 'అనువాద కోరికలు',
        'అనువాద ప్రమాణాలు'
    ]
    
    lines = cleaned_text.split('\n')
    filtered_lines = []
    for line in lines:
        line_stripped = line.strip()
        
        # Skip empty lines (we'll add them back later if needed)
        if not line_stripped:
            # Keep empty lines but limit consecutive ones
            if not filtered_lines or filtered_lines[-1].strip():
                filtered_lines.append(line)
            continue
        
        # Skip lines that START with instruction keywords (more precise)
        line_lower = line_stripped.lower()
        # Check if line starts with numbered instruction pattern
        if re.match(r'^\s*\d+\.\s+', line_stripped):
            # Check if it contains instruction keywords
            if any(keyword.lower() in line_lower for keyword in instruction_keywords):
                continue
        # Check if line starts with instruction header
        elif any(line_lower.startswith(keyword.lower()) for keyword in ['indic language', 'critical requirements', 'important terminology', 'text to translate', 'previous context']):
            continue
        
        # Skip lines that are just terminology mappings (with arrow)
        if re.match(r'^\s*[-•]\s*[\'"].*[\'"]\s*[→→].*', line):
            continue
        
        # Skip numbered instruction lines (1. 2. 3. etc.)
        if re.match(r'^\s*\d+\.\s+(Maintain|Use|For|PROPER|DATES|TECHNICAL|MAINTAIN|PRESERVE|MIXED|CONSISTENCY|LANGUAGE|If you|మొత్తం|అధికారిక|ప్రామాణిక)', line, re.IGNORECASE):
            continue
        
        # Skip lines that are clearly section headers (all caps or with special markers)
        if re.match(r'^[A-Z\s&/↔]+:$', line_stripped) and len(line_stripped) < 50:
            continue
        
        # Keep the line if it passed all filters
        filtered_lines.append(line)
    
    cleaned_text = '\n'.join(filtered_lines).strip()
    
    # Remove multiple consecutive newlines
    cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
    
    return cleaned_text.strip()

def get_indic_lang_code(lang_code):
    """
    Maps language codes (en, te, hi, etc.) to IndicTransToolkit format (eng_Latn, tel_Telu, hin_Deva, etc.)
    """
    lang_mapping = {
        'en': 'eng_Latn',
        'te': 'tel_Telu',
        'hi': 'hin_Deva',
        'ta': 'tam_Taml',
        'kn': 'kan_Knda',
        'ml': 'mal_Mlym',
        'mr': 'mar_Deva',
        'gu': 'guj_Gujr',
        'pa': 'pan_Guru',
        'bn': 'ben_Beng',
        'or': 'ory_Orya',
        'as': 'asm_Asam',
    }
    return lang_mapping.get(lang_code.lower(), None)

def is_indic_translation_supported(src_lang, target_lang):
    """
    Check if IndicTransToolkit can handle this translation pair.
    Supports Indic languages <-> English.
    """
    if not INDIC_TRANS_AVAILABLE or not USE_NMT:
        return False
    
    indic_languages = ['en', 'te', 'hi', 'ta', 'kn', 'ml', 'mr', 'gu', 'pa', 'bn', 'or', 'as']
    src_indic = get_indic_lang_code(src_lang)
    tgt_indic = get_indic_lang_code(target_lang)
    
    # Check if both languages can be mapped and at least one is Indic
    if src_indic and tgt_indic:
        # IndicTransToolkit supports Indic <-> English translations
        return (src_lang.lower() == 'en' and target_lang.lower() in indic_languages) or \
               (src_lang.lower() in indic_languages and target_lang.lower() == 'en') or \
               (src_lang.lower() in indic_languages and target_lang.lower() in indic_languages)
    return False

def load_nmt_model():
    """
    Load the IndicTrans2 NMT model (loads once, reuses for subsequent calls).
    """
    global _nmt_model, _nmt_tokenizer, _nmt_processor, _nmt_device, NMT_TIMEOUT_SECONDS
    
    if not INDIC_TRANS_AVAILABLE:
        return False
    
    if _nmt_model is not None:
        return True  # Already loaded
    
    try:
        logger.info("Loading IndicTrans2 NMT model...")
        model_name = "ai4bharat/indictrans2-indic-en-1B"
        _nmt_tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        _nmt_model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)
        _nmt_processor = IndicProcessor(inference=True)
        
        # Check for CUDA availability
        if torch.cuda.is_available():
            _nmt_device = "cuda"
            logger.info(f"CUDA available! Using GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        else:
            _nmt_device = "cpu"
            logger.warning("CUDA not available, using CPU (will be slower)")
        
        _nmt_model.to(_nmt_device)
        _nmt_model.eval()
        
        # Optimize for GPU if available
        if _nmt_device == "cuda":
            # Enable optimizations for faster inference
            torch.backends.cudnn.benchmark = True
            logger.info("GPU optimizations enabled")
            # Update timeout for GPU (much faster, can handle longer timeouts)
            if NMT_TIMEOUT_SECONDS == 60:  # Only update if using default
                NMT_TIMEOUT_SECONDS = 60
        else:
            # CPU is slower, use shorter timeout
            if NMT_TIMEOUT_SECONDS == 60:  # Only update if using default
                NMT_TIMEOUT_SECONDS = 15
        
        logger.info(f"NMT model loaded successfully on {_nmt_device}")
        logger.info(f"NMT timeout set to {NMT_TIMEOUT_SECONDS} seconds")
        return True
    except Exception as e:
        logger.error(f"Failed to load NMT model: {e}")
        return False

def translate_with_nmt(input_sentences, src_lang, target_lang, timeout_seconds=NMT_TIMEOUT_SECONDS):
    """
    Translate using IndicTransToolkit NMT model with timeout.
    
    Args:
        input_sentences: List of sentences to translate
        src_lang: Source language code (e.g., 'en', 'te', 'hi')
        target_lang: Target language code (e.g., 'en', 'te', 'hi')
        timeout_seconds: Maximum time to wait for translation
    
    Returns:
        List of translated sentences, or None if translation fails or times out
    """
    if not load_nmt_model():
        return None
    
    import threading
    
    result = [None]
    exception_occurred = [False]
    
    def translate_worker():
        try:
            # Map language codes to IndicTransToolkit format
            src_indic = get_indic_lang_code(src_lang)
            tgt_indic = get_indic_lang_code(target_lang)
            
            if not src_indic or not tgt_indic:
                logger.warning(f"Language mapping not available for {src_lang} -> {target_lang}")
                return
            
            # Optimize batch size based on device (GPU can handle larger batches)
            if _nmt_device == "cuda":
                max_batch_size = 32  # Larger batches on GPU for better throughput
            else:
                max_batch_size = 10  # Smaller batches on CPU
            all_translations = []
            
            for i in range(0, len(input_sentences), max_batch_size):
                batch_sentences = input_sentences[i:i+max_batch_size]
                
                # Preprocess batch
                batch = _nmt_processor.preprocess_batch(
                    batch_sentences,
                    src_lang=src_indic,
                    tgt_lang=tgt_indic,
                )
                
                # Tokenize
                inputs = _nmt_tokenizer(
                    batch,
                    truncation=True,
                    padding="longest",
                    return_tensors="pt",
                    return_attention_mask=True,
                ).to(_nmt_device)
                
                # Generate translations (optimized for GPU if available)
                with torch.no_grad():
                    if _nmt_device == "cuda":
                        # GPU can handle beam search efficiently
                        generated_tokens = _nmt_model.generate(
                            **inputs,
                            use_cache=True,  # Use cache on GPU for speed
                            min_length=0,
                            max_length=512,  # Longer sequences on GPU
                            num_beams=3,  # Beam search for better quality on GPU
                            num_return_sequences=1,
                            do_sample=False,
                        )
                    else:
                        # CPU: use greedy decoding for speed
                        generated_tokens = _nmt_model.generate(
                            **inputs,
                            use_cache=False,
                            min_length=0,
                            max_length=256,
                            num_beams=1,  # Greedy decoding (faster on CPU)
                            num_return_sequences=1,
                            do_sample=False,
                        )
                
                # Decode
                try:
                    with _nmt_tokenizer.as_target_tokenizer():
                        generated_tokens = _nmt_tokenizer.batch_decode(
                            generated_tokens.detach().cpu().tolist(),
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=True,
                        )
                except:
                    generated_tokens = _nmt_tokenizer.batch_decode(
                        generated_tokens.detach().cpu().tolist(),
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True,
                    )
                
                # Postprocess
                batch_translations = _nmt_processor.postprocess_batch(generated_tokens, lang=tgt_indic)
                all_translations.extend(batch_translations)
            
            result[0] = all_translations
        except Exception as e:
            logger.error(f"NMT translation failed: {e}")
            exception_occurred[0] = True
    
    # Run translation in a thread with timeout
    thread = threading.Thread(target=translate_worker)
    thread.daemon = True
    thread.start()
    thread.join(timeout=timeout_seconds)
    
    if thread.is_alive():
        logger.warning(f"NMT translation timed out after {timeout_seconds} seconds, falling back to Ollama-only")
        return None
    
    if exception_occurred[0]:
        return None
    
    return result[0]

def get_default_glossary(src_lang, target_lang):
    """
    Returns a default glossary of common terms for Indic language translations.
    This helps maintain consistency across the document.
    """
    glossary = {}
    
    # English to Telugu common terms
    if src_lang == 'en' and target_lang == 'te':
        glossary = {
            'Director': 'నిర్దేశకుడు',
            'Department': 'శాఖ',
            'Translation': 'అనువాదం',
            'Document': 'పత్రం',
            'Requirement': 'అవసరం',
            'Project': 'ప్రాజెక్ట్',
            'Module': 'మాడ్యూల్',
            'System': 'వ్యవస్థ',
            'Development': 'అభివృద్ధి',
            'Implementation': 'అమలు',
            'Validation': 'ధృవీకరణ',
            'Research': 'పరిశోధన',
            'Enhancement': 'వృద్ధి',
            'Integration': 'సమీకరణ',
            'Workflow': 'పని ప్రవాహం',
            'Proof of Concept': 'కాన్సెప్ట్ రుజువు',
            'User Interface': 'వినియోగదారు ఇంటర్ఫేస్',
            'Data': 'డేటా',
            'Source': 'మూలం',
            'Target': 'లక్ష్యం',
        }
    # Telugu to English common terms
    elif src_lang == 'te' and target_lang == 'en':
        glossary = {
            'నిర్దేశకుడు': 'Director',
            'శాఖ': 'Department',
            'అనువాదం': 'Translation',
            'పత్రం': 'Document',
            'అవసరం': 'Requirement',
            'ప్రాజెక్ట్': 'Project',
            'మాడ్యూల్': 'Module',
            'వ్యవస్థ': 'System',
            'అభివృద్ధి': 'Development',
            'అమలు': 'Implementation',
            'ధృవీకరణ': 'Validation',
            'పరిశోధన': 'Research',
            'వృద్ధి': 'Enhancement',
            'సమీకరణ': 'Integration',
            'పని ప్రవాహం': 'Workflow',
            'కాన్సెప్ట్ రుజువు': 'Proof of Concept',
            'వినియోగదారు ఇంటర్ఫేస్': 'User Interface',
            'డేటా': 'Data',
            'మూలం': 'Source',
            'లక్ష్యం': 'Target',
        }
    
    return glossary

def detect_source_language(doc, min_words=50):
    """
    Detects the source language of the document by collecting text until reaching min_words.
    """
    collected_text = ''
    word_count = 0
    for para in doc.paragraphs:
        paragraph_text = ''.join(run.text for run in para.runs).strip()
        if paragraph_text:
            collected_text += ' ' + paragraph_text
            word_count += len(paragraph_text.split())
            if word_count >= min_words:
                break

    if word_count == 0:
        logger.error("Not enough text to detect source language.")
        return None

    try:
        src_lang = detect(collected_text)
        logger.info(f"Detected source language: {src_lang}")
        return src_lang
    except LangDetectException as e:
        logger.error(f"Language detection failed: {e}")
        return None

def call_ollama_api_for_refinement(text, src_lang, target_lang, model, api_token, nmt_output=None):
    """
    Call Ollama API to refine NMT output for better legal/structural quality.
    This is specifically for refinement, not direct translation.
    """
    import os
    
    # Determine API URL
    ollama_base = os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434')
    
    if api_token and api_token.strip():
        api_url = os.environ.get('OLLAMA_API_URL', f'{ollama_base}/ollama/api/generate')
    else:
        api_url = os.environ.get('OLLAMA_API_URL', f'{ollama_base}/api/generate')
    
    # Language-specific instructions
    lang_instructions = {
        'te': {
            'name': 'Telugu (తెలుగు)',
            'formal': 'ప్రామాణిక తెలుగు',
            'terms': {
                'Government': 'ప్రభుత్వం',
                'Andhra Pradesh': 'ఆంధ్రప్రదేశ్',
                'Director': 'నిర్దేశకుడు',
                'Department': 'శాఖ',
                'Secretary': 'సెక్రటరీ',
                'Committee': 'కమిటీ',
            }
        }
    }
    
    lang_info = lang_instructions.get(target_lang.lower(), {})
    
    # Build refinement prompt (simplified to avoid leakage)
    prompt_parts = []
    prompt_parts.append(f"Refine this {src_lang} to {target_lang} translation for a government document:")
    prompt_parts.append("")
    
    if nmt_output:
        prompt_parts.append("Current translation (needs improvement):")
        prompt_parts.append(nmt_output)
        prompt_parts.append("")
        prompt_parts.append("Issues to fix:")
        prompt_parts.append("- Remove any remaining English words")
        prompt_parts.append("- Ensure 100% target language")
        prompt_parts.append("- Translate: Government→ప్రభుత్వం, Andhra Pradesh→ఆంధ్రప్రదేశ్")
    else:
        prompt_parts.append("Text:")
        prompt_parts.append(text)
    
    prompt_parts.append("")
    prompt_parts.append("Output only the refined translation. No instructions.")
    
    prompt = "\n".join(prompt_parts)
    
    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False
    }
    
    headers = {
        'Content-Type': 'application/json'
    }
    
    if api_token and api_token.strip():
        headers['Authorization'] = f'Bearer {api_token}'
    
    try:
        logger.debug(f"Sending refinement request to {api_url}")
        response = requests.post(api_url, json=payload, headers=headers, timeout=300)
        if response.status_code == 200:
            response_json = response.json()
            refined_text = response_json.get('response', response_json.get('text', '')).strip()
            refined_text = clean_translation_output(refined_text, src_lang, target_lang)
            logger.debug(f"Refined text received")
            return refined_text
        else:
            logger.error(f"Refinement API request failed with status code {response.status_code}")
            return nmt_output if nmt_output else text  # Return original if refinement fails
    except Exception as e:
        logger.exception(f"An error occurred while calling the Ollama API for refinement: {e}")
        return nmt_output if nmt_output else text  # Return original if refinement fails

def call_ollama_api(text, src_lang, target_lang, model, api_token, context=None, glossary=None):
    import os
    
    # Determine API URL based on environment or token presence
    # Standard Ollama: http://localhost:11434/api/generate
    # Open-WebUI: http://<host>:3000/ollama/api/generate
    ollama_base = os.environ.get('OLLAMA_BASE_URL', 'http://localhost:11434')
    
    # If API token is provided, assume Open-WebUI format, otherwise standard Ollama
    if api_token and api_token.strip():
        # Open-WebUI format (requires token)
        api_url = os.environ.get('OLLAMA_API_URL', f'{ollama_base}/ollama/api/generate')
    else:
        # Standard Ollama format (no token needed)
        api_url = os.environ.get('OLLAMA_API_URL', f'{ollama_base}/api/generate')

    # Check if this is an Indic language translation
    indic_languages = ['te', 'hi', 'ta', 'kn', 'ml', 'mr', 'gu', 'pa', 'bn', 'or', 'as']
    is_indic_translation = (src_lang in indic_languages or target_lang in indic_languages) or \
                          (src_lang == 'en' and target_lang in indic_languages) or \
                          (src_lang in indic_languages and target_lang == 'en')
    
    # Build enhanced prompt optimized for Indic languages
    prompt_parts = []
    prompt_parts.append(f"Translate the following text from {src_lang} to {target_lang}.")
    
    if is_indic_translation:
        # Simplified, concise prompt to avoid leakage
        prompt_parts.append("Translate from English to Telugu. Rules:")
        prompt_parts.append("- Translate EVERY word completely. No English words should remain.")
        prompt_parts.append("- Use formal Telugu for government documents.")
        prompt_parts.append("- Translate: Government→ప్రభుత్వం, Andhra Pradesh→ఆంధ్రప్రదేశ్, Director→నిర్దేశకుడు, Department→శాఖ")
        prompt_parts.append("- Keep dates, numbers, file numbers (G.O.Rt.No.) unchanged.")
        prompt_parts.append("- Keep person names unchanged, translate titles.")
        prompt_parts.append("- Be consistent: use same translation for same terms.")
    else:
        prompt_parts.append("CRITICAL REQUIREMENTS:")
        prompt_parts.append("1. Maintain CONSISTENT terminology throughout the entire document.")
        prompt_parts.append("2. Use professional, formal language appropriate for official documents.")
        prompt_parts.append("3. Preserve the exact same tone and style as the source text.")
        prompt_parts.append("4. Keep names, dates, URLs, numbers, and technical terms in their original form unless they have standard translations.")
        prompt_parts.append("5. Maintain the same document structure and formatting indicators.")
    
    if glossary:
        prompt_parts.append(f"\nIMPORTANT TERMINOLOGY (use these exact translations):")
        for term, translation in glossary.items():
            prompt_parts.append(f"- '{term}' → '{translation}'")
    
    if context:
        prompt_parts.append(f"\nPREVIOUS CONTEXT (for consistency reference):")
        prompt_parts.append(context[:500] + "..." if len(context) > 500 else context)
    
    prompt_parts.append(f"\nText to translate:\n{text}\n")
    prompt_parts.append("Output only the translation. No instructions, no explanations, no metadata.")
    
    prompt = "\n".join(prompt_parts)

    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False
    }

    headers = {
        'Content-Type': 'application/json'
    }
    
    # Only add Authorization header if token is provided
    if api_token and api_token.strip():
        headers['Authorization'] = f'Bearer {api_token}'

    try:
        logger.debug(f"Sending API request to {api_url} with payload: {payload}")
        response = requests.post(api_url, json=payload, headers=headers, timeout=300)
        logger.debug(f"Received response with status code {response.status_code}")
        if response.status_code == 200:
            response_json = response.json()
            logger.debug(f"API response JSON: {response_json}")
            # Handle both standard Ollama and Open-WebUI response formats
            translated_text = response_json.get('response', response_json.get('text', '')).strip()
            logger.debug(f"Raw translated text: {translated_text}")
            
            # Clean up any prompt text that might have leaked through
            translated_text = clean_translation_output(translated_text, src_lang, target_lang)
            logger.debug(f"Cleaned translated text: {translated_text}")
            return translated_text
        else:
            logger.error(f"API request failed with status code {response.status_code}")
            logger.error(f"Response: {response.text}")
            return text
    except Exception as e:
        logger.exception(f"An error occurred while calling the Ollama API: {e}")
        return text

def translate_with_google_cloud(text, src_lang, target_lang, api_key):
    """
    Translate using Google Cloud Translation API.
    Supports both single text and list of texts for batching.
    """
    try:
        # Map language codes to Google Cloud format
        lang_map = {
            'en': 'en',
            'te': 'te',
            'hi': 'hi',
            'ta': 'ta',
            'kn': 'kn',
            'ml': 'ml',
            'mr': 'mr',
            'gu': 'gu',
            'bn': 'bn',
        }
        
        source = lang_map.get(src_lang.lower(), src_lang)
        target = lang_map.get(target_lang.lower(), target_lang)
        
        url = f"https://translation.googleapis.com/language/translate/v2?key={api_key}"
        
        # Handle both single string and list of strings
        if isinstance(text, list):
            texts = text
        else:
            texts = [text]
        
        # Google Cloud Translation API v2 expects form data
        # Can send multiple 'q' parameters for batching
        # Use a list of tuples for form data (not dict, to allow multiple 'q' params)
        form_data = [
            ('source', source),
            ('target', target),
            ('format', 'text')
        ]
        for t in texts:
            form_data.append(('q', t))
        
        response = requests.post(url, data=form_data, timeout=30)
        
        if response.status_code == 200:
            result = response.json()
            translations = result['data']['translations']
            
            # Return list if input was list, single string if input was string
            if isinstance(text, list):
                return [t['translatedText'] for t in translations]
            else:
                return translations[0]['translatedText']
        else:
            logger.error(f"Google Cloud Translation failed: {response.status_code} - {response.text}")
            return text if not isinstance(text, list) else text
    except Exception as e:
        logger.exception(f"Google Cloud Translation error: {e}")
        return text if not isinstance(text, list) else text

def translate_text(text, src_lang, target_lang, model, api_token, context=None, glossary=None, translation_method='auto', google_api_key=None):
    """
    Translate text using the specified method.
    
    Args:
        translation_method: 'ollama', 'nmt+ollama', 'google', or 'auto'
        google_api_key: Google Cloud Translation API key (required if method is 'google')
    """
    logger.debug(f"Text to translate: '{text}'")
    logger.info(f"Translation method requested: {translation_method}")

    if not text or not text.strip():
        logger.warning(f"Text is empty or whitespace: '{text}'")
        return text

    if src_lang == target_lang:
        logger.info(f"Source language and target language are the same for '{text}'. No translation needed.")
        return text

    # Google Cloud Translation - check FIRST and return immediately
    if translation_method == 'google':
        if not google_api_key or not google_api_key.strip():
            logger.warning("Google API key not provided, falling back to Ollama-only")
            translation_method = 'ollama'  # Change method to ollama for fallback
        else:
            logger.info(f"Using Google Cloud Translation for {src_lang} -> {target_lang}")
            result = translate_with_google_cloud(text, src_lang, target_lang, google_api_key)
            return result
    
    # Ollama-only translation - check BEFORE NMT (including fallback from Google)
    if translation_method == 'ollama':
        logger.info(f"Using Ollama-only translation for {src_lang} -> {target_lang}")
        translated_text = call_ollama_api(text, src_lang, target_lang, model, api_token, context, glossary)
        return translated_text
    
    # NMT + Ollama refinement (only if method is 'nmt+ollama' or 'auto')
    if translation_method == 'nmt+ollama' or translation_method == 'auto':
        use_nmt = is_indic_translation_supported(src_lang, target_lang) if translation_method == 'auto' else True
        
        if use_nmt:
            logger.info(f"Using NMT + Ollama refinement for {src_lang} -> {target_lang}")
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            
            if not paragraphs:
                paragraphs = [text] if text.strip() else []
            
            nmt_translations = translate_with_nmt(paragraphs, src_lang, target_lang, timeout_seconds=NMT_TIMEOUT_SECONDS)
            
            if nmt_translations and len(nmt_translations) > 0:
                nmt_output = "\n\n".join(nmt_translations)
                logger.info(f"NMT translation completed ({len(nmt_translations)} paragraphs), refining with Ollama...")
                refined_text = call_ollama_api_for_refinement(
                    text, src_lang, target_lang, model, api_token, nmt_output
                )
                return refined_text
            else:
                logger.warning("NMT translation failed or timed out, falling back to Ollama-only")
        else:
            logger.info("NMT not supported for this language pair, using Ollama-only")
    
    # Default fallback: Ollama-only translation
    logger.info(f"Using Ollama-only translation for {src_lang} -> {target_lang}")
    translated_text = call_ollama_api(text, src_lang, target_lang, model, api_token, context, glossary)
    return translated_text

def process_paragraph(para, src_lang, model, target_lang, api_token, context=None, glossary=None, translation_method='auto', google_api_key=None):
    try:
        paragraph_text = ''.join(run.text for run in para.runs)
        logger.debug(f"Original paragraph text: '{paragraph_text}'")
        if paragraph_text.strip():
            translated_text = translate_text(paragraph_text, src_lang, target_lang, model, api_token, context, glossary, translation_method, google_api_key)
            # Clear existing runs
            for run in para.runs:
                run.text = ''
            # Add a new run with the translated text
            para.add_run(translated_text)
            logger.debug(f"Translated paragraph text: '{translated_text}'")
            return translated_text
        else:
            logger.debug("Paragraph is empty or whitespace.")
            return ""
    except Exception as e:
        logger.exception(f"An error occurred while processing paragraph: {e}")
        return ""

def translate_table_cell(cell, src_lang, target_lang, model, api_token, context, glossary, translation_method, google_api_key):
    """
    Translate all paragraphs in a single table cell.
    Returns list of translated texts.
    """
    translated_paras = []
    cell_texts = []
    
    # Collect all paragraph texts - iterate directly, don't use cell.text
    for para in cell.paragraphs:
        para_text = ''.join(run.text for run in para.runs).strip()
        if para_text:
            cell_texts.append(para_text)
        else:
            cell_texts.append("")  # Preserve empty paragraph structure
    
    if not any(cell_texts):
        return []  # Nothing to translate
    
    # Translate all paragraphs in this cell
    if translation_method == 'google' and google_api_key:
        # Batch translate with Google
        translated_list = translate_with_google_cloud(cell_texts, src_lang, target_lang, google_api_key)
    else:
        # For Ollama/NMT: translate one by one with context
        translated_list = []
        for text in cell_texts:
            if not text.strip():
                translated_list.append("")
                continue
            translated = translate_text(
                text, src_lang, target_lang, model, api_token,
                context, glossary, translation_method, google_api_key
            )
            translated_list.append(translated if translated else "")
    
    # Apply translations back to paragraphs
    # Clear all paragraphs first using para.clear() which is safer
    for para in cell.paragraphs:
        para.clear()
    
    # Add translated text to paragraphs
    for i, translated in enumerate(translated_list):
        if i < len(cell.paragraphs):
            para = cell.paragraphs[i]
        else:
            para = cell.add_paragraph()
        if translated and translated.strip():
            para.add_run(translated.strip())
    
    return translated_list

def process_document(input_file, output_file, model, target_lang, api_token, src_lang=None, batch_size=3, translation_method='auto', google_api_key=None):
    """
    Process document with context-aware translation for consistency.
    
    Args:
        batch_size: Number of paragraphs to translate together for context (default: 3)
    """
    try:
        logger.info(f"Opening document '{input_file}'")
        doc = Document(input_file)

        # Use provided source language or detect it
        if src_lang:
            logger.info(f"Using provided source language: {src_lang}")
        else:
            logger.info("Detecting source language...")
            src_lang = detect_source_language(doc)
            if not src_lang:
                logger.error("Source language detection failed. Exiting.")
                return

        # Build translation context (previous translated paragraphs)
        translation_context = []
        
        # Load default glossary for Indic languages (especially Telugu)
        glossary = get_default_glossary(src_lang, target_lang)

        logger.info("Processing main document paragraphs with context-aware translation")
        
        # Filter out empty paragraphs first
        non_empty_paragraphs = []
        for para in doc.paragraphs:
            para_text = ''.join(run.text for run in para.runs).strip()
            if para_text and len(para_text) > 0:  # Only include non-empty paragraphs
                non_empty_paragraphs.append((para, para_text))
        
        logger.info(f"Found {len(non_empty_paragraphs)} non-empty paragraphs out of {len(doc.paragraphs)} total paragraphs")
        
        # Process paragraphs in batches for better context
        for i in range(0, len(non_empty_paragraphs), batch_size):
            batch = non_empty_paragraphs[i:i+batch_size]
            batch_text = []
            batch_paras = []
            
            # Collect batch text and paragraph objects
            for para_obj, para_text in batch:
                if para_text and len(para_text.strip()) > 0:
                    batch_text.append(para_text)
                    batch_paras.append(para_obj)
            
            if not batch_text:
                continue
            
            # Combine batch for translation with context
            combined_text = "\n\n".join(batch_text)
            context_window = "\n\n".join(translation_context[-2:]) if translation_context else None
            
            logger.info(f"Translating batch {i//batch_size + 1} ({len(batch_text)} paragraphs)")
            translated_batch = translate_text(combined_text, src_lang, target_lang, model, api_token, context_window, glossary, translation_method, google_api_key)
            
            # Split translated text back to paragraphs (handle newlines)
            translated_paragraphs = translated_batch.split("\n\n")
            
            # Update paragraphs in document
            para_idx = 0
            for para in batch_paras:
                # Clear existing runs
                for run in para.runs:
                    run.text = ''
                # Add translated text
                if para_idx < len(translated_paragraphs):
                    translated_text = translated_paragraphs[para_idx].strip()
                    if translated_text:  # Only add if not empty
                        para.add_run(translated_text)
                        translation_context.append(translated_text)
                    para_idx += 1
                else:
                    # Fallback if split didn't work - use the whole batch
                    if translated_batch.strip():
                        para.add_run(translated_batch.strip())
                        translation_context.append(translated_batch.strip())
                    break

        logger.info("Processing tables in the document")
        num_tables = len(doc.tables)
        logger.info(f"Found {num_tables} table(s) in document")
        
        # Use batch translation for Google, per-cell for Ollama/NMT
        if translation_method == 'google' and google_api_key:
            # Collect ALL paragraphs from ALL tables first
            all_table_texts = []
            cell_mapping = []  # (table_idx, row_idx, cell_idx, para_idx, cell, para)
            
            for table_idx, table in enumerate(doc.tables):
                logger.debug(f"Collecting paragraphs from table {table_idx + 1}/{num_tables}")
                for row_idx, row in enumerate(table.rows):
                    for cell_idx, cell in enumerate(row.cells):
                        cell_paras = list(cell.paragraphs)
                        for para_idx, para in enumerate(cell_paras):
                            para_text = ''.join(run.text for run in para.runs).strip()
                            if para_text:
                                all_table_texts.append(para_text)
                                cell_mapping.append((table_idx, row_idx, cell_idx, para_idx, cell, para))
                                logger.debug(f"Found T:{table_idx} R:{row_idx} C:{cell_idx} P:{para_idx}: '{para_text[:50]}...'")
            
            if all_table_texts:
                logger.info(f"Collected {len(all_table_texts)} total table paragraphs to translate.")
                
                # Google's limit is 128. We'll use 100 to be safe.
                BATCH_LIMIT = 100
                all_translated_texts = []
                
                num_chunks = (len(all_table_texts) + BATCH_LIMIT - 1) // BATCH_LIMIT
                for i in range(0, len(all_table_texts), BATCH_LIMIT):
                    chunk_texts = all_table_texts[i:i + BATCH_LIMIT]
                    chunk_num = i // BATCH_LIMIT + 1
                    logger.info(f"Translating table chunk {chunk_num}/{num_chunks} ({len(chunk_texts)} paragraphs)")
                    
                    translated_chunk = translate_with_google_cloud(chunk_texts, src_lang, target_lang, google_api_key)
                    
                    # Check if translation failed (it returns original text on failure)
                    if not translated_chunk or len(translated_chunk) != len(chunk_texts):
                        logger.error(f"Translation chunk {chunk_num} failed! Using original text for this chunk.")
                        all_translated_texts.extend(chunk_texts)  # Add originals as fallback
                    else:
                        all_translated_texts.extend(translated_chunk)  # Add successful translations
                
                # Apply translations back to paragraphs
                logger.info("All table chunks translated. Applying updates to document...")
                
                if len(all_translated_texts) != len(cell_mapping):
                    logger.error(f"CRITICAL: Mismatch after translation. Expected {len(cell_mapping)} items, got {len(all_translated_texts)}. Aborting table update.")
                else:
                    # Apply translations back to paragraphs
                    for (t_idx, r_idx, c_idx, p_idx, cell, para), original_text, translated in zip(cell_mapping, all_table_texts, all_translated_texts):
                        try:
                            # SAFER UPDATE: Clear runs, don't use para.clear() or check 'if para in cell.paragraphs'
                            for run in para.runs:
                                run.text = ''
                            
                            if translated and translated.strip():
                                para.add_run(translated.strip())
                                translation_context.append(translated.strip())
                                logger.debug(f"✓ Applied translation to T:{t_idx} R:{r_idx} C:{c_idx} P:{p_idx}")
                            else:
                                logger.warning(f"✗ Empty translation for T:{t_idx} R:{r_idx} C:{c_idx} P:{p_idx}: '{original_text[:40]}'")
                        except Exception as e:
                            logger.error(f"Error applying translation to T:{t_idx} R:{r_idx} C:{c_idx} P:{p_idx}: {e}")
                            # Try to restore original text
                            try:
                                for run in para.runs:
                                    run.text = ''
                                para.add_run(original_text)  # Put original back
                            except:
                                pass  # Failed to restore
            else:
                logger.warning("No table cell paragraphs with text found to translate")
        else:
            # Ollama/NMT: per-cell with context using helper function
            cell_count = 0
            for table_idx, table in enumerate(doc.tables):
                logger.info(f"Processing table {table_idx + 1}/{num_tables} with {len(table.rows)} rows")
                for row_idx, row in enumerate(table.rows):
                    for cell_idx, cell in enumerate(row.cells):
                        # Get context window for this cell
                        context_window = "\n\n".join(translation_context[-2:]) if translation_context else None
                        
                        # Use helper function to translate all paragraphs in cell
                        translated_paras = translate_table_cell(
                            cell, src_lang, target_lang, model, api_token,
                            context_window, glossary, translation_method, google_api_key
                        )
                        
                        if translated_paras:
                            # Count non-empty translations
                            non_empty = [t for t in translated_paras if t and t.strip()]
                            cell_count += len(non_empty)
                            translation_context.extend(non_empty)
                            logger.debug(f"Translated {len(non_empty)} paragraphs in Table {table_idx}, Row {row_idx}, Cell {cell_idx}")
            
            logger.info(f"Processed {cell_count} table cell paragraphs")

        logger.info("Processing headers and footers")
        # Batch header/footer translations for efficiency (especially for Google Cloud)
        if translation_method == 'google':
            # Collect all header/footer texts first
            header_footer_texts = []
            header_footer_paras = []
            for section in doc.sections:
                header = section.header
                footer = section.footer
                for para in header.paragraphs:
                    para_text = ''.join(run.text for run in para.runs).strip()
                    if para_text:
                        header_footer_texts.append(para_text)
                        header_footer_paras.append(para)
                for para in footer.paragraphs:
                    para_text = ''.join(run.text for run in para.runs).strip()
                    if para_text:
                        header_footer_texts.append(para_text)
                        header_footer_paras.append(para)
            
            if header_footer_texts:
                logger.info(f"Batch translating {len(header_footer_texts)} header/footer paragraphs with Google Cloud")
                # Translate all at once
                translated_texts = translate_with_google_cloud(header_footer_texts, src_lang, target_lang, google_api_key)
                
                # Apply translations back
                for para, translated in zip(header_footer_paras, translated_texts):
                    for run in para.runs:
                        run.text = ''
                    para.add_run(translated)
        else:
            # For Ollama/NMT, process individually for context
            for section in doc.sections:
                header = section.header
                footer = section.footer
                for para in header.paragraphs:
                    para_text = ''.join(run.text for run in para.runs).strip()
                    if para_text:
                        context_window = "\n\n".join(translation_context[-2:]) if translation_context else None
                        translated = translate_text(para_text, src_lang, target_lang, model, api_token, context_window, glossary, translation_method, google_api_key)
                        for run in para.runs:
                            run.text = ''
                        para.add_run(translated)
                for para in footer.paragraphs:
                    para_text = ''.join(run.text for run in para.runs).strip()
                    if para_text:
                        context_window = "\n\n".join(translation_context[-2:]) if translation_context else None
                        translated = translate_text(para_text, src_lang, target_lang, model, api_token, context_window, glossary, translation_method, google_api_key)
                        for run in para.runs:
                            run.text = ''
                        para.add_run(translated)

        doc.save(output_file)
        logger.info(f"Document saved to '{output_file}'")
        logger.info("Translation completed with context-aware consistency")
    except Exception as e:
        logger.exception(f"An error occurred while processing the document: {e}")

def update_document_with_edits(file_path, edited_paragraphs, edited_tables=None, edited_headers=None, edited_footers=None):
    """
    Update a document with edited content from the preview.
    Uses stable paragraph indices that match extract_document_structure.
    
    Args:
        file_path: Path to the document file
        edited_paragraphs: List of dicts with {'index': int, 'text': str}
        edited_tables: List of dicts with table edits (optional)
        edited_headers: List of dicts with header edits (optional)
        edited_footers: List of dicts with footer edits (optional)
    """
    try:
        logger.info(f"Updating document '{file_path}' with edited content")
        doc = Document(file_path)
        
        # Update paragraphs - use the SAME indexing as extract_document_structure
        # extract_document_structure uses actual document paragraph indices (idx from enumerate)
        if edited_paragraphs:
            logger.info(f"Applying {len(edited_paragraphs)} paragraph edits")
            
            for edit in edited_paragraphs:
                para_index = edit.get('index')
                new_text = edit.get('text', '').strip()
                
                # Use actual document paragraph index (matching extract_document_structure)
                if para_index < len(doc.paragraphs):
                    para = doc.paragraphs[para_index]
                    # Verify this paragraph has text (matching extract_document_structure logic)
                    para_text = ''.join(run.text for run in para.runs).strip()
                    if para_text:  # Only update if it was a non-empty paragraph
                        # Clear existing runs
                        for run in para.runs:
                            run.text = ''
                        # Add new text
                        if new_text:
                            para.add_run(new_text)
                        logger.debug(f"Updated paragraph {para_index}: '{new_text[:50]}...'")
                    else:
                        logger.warning(f"Paragraph {para_index} is empty, skipping update")
                else:
                    logger.warning(f"Paragraph index {para_index} out of range (document has {len(doc.paragraphs)} paragraphs)")
        
        # Update tables
        if edited_tables:
            for table_edit in edited_tables:
                table_index = table_edit.get('index')
                edited_rows = table_edit.get('rows', [])
                if table_index < len(doc.tables):
                    table = doc.tables[table_index]
                    for row_edit in edited_rows:
                        row_index = row_edit.get('index')
                        edited_cells = row_edit.get('cells', [])
                        if row_index < len(table.rows):
                            row = table.rows[row_index]
                            for cell_edit in edited_cells:
                                cell_index = cell_edit.get('index')
                                new_text = cell_edit.get('text', '').strip()
                                if cell_index < len(row.cells):
                                    cell = row.cells[cell_index]
                                    # Clear all paragraphs in cell
                                    for para in cell.paragraphs:
                                        for run in para.runs:
                                            run.text = ''
                                    # Add new text to first paragraph
                                    if cell.paragraphs:
                                        if new_text:
                                            cell.paragraphs[0].add_run(new_text)
                                    else:
                                        if new_text:
                                            cell.add_paragraph().add_run(new_text)
        
        # Update headers
        if edited_headers:
            for header_edit in edited_headers:
                section_index = header_edit.get('section')
                new_text = header_edit.get('text', '').strip()
                if section_index < len(doc.sections):
                    section = doc.sections[section_index]
                    header = section.header
                    for para in header.paragraphs:
                        para_text = ''.join(run.text for run in para.runs).strip()
                        if para_text:  # Only update non-empty paragraphs
                            for run in para.runs:
                                run.text = ''
                            if new_text:
                                para.add_run(new_text)
        
        # Update footers
        if edited_footers:
            for footer_edit in edited_footers:
                section_index = footer_edit.get('section')
                new_text = footer_edit.get('text', '').strip()
                if section_index < len(doc.sections):
                    section = doc.sections[section_index]
                    footer = section.footer
                    for para in footer.paragraphs:
                        para_text = ''.join(run.text for run in para.runs).strip()
                        if para_text:  # Only update non-empty paragraphs
                            for run in para.runs:
                                run.text = ''
                            if new_text:
                                para.add_run(new_text)
        
        doc.save(file_path)
        logger.info(f"Document updated and saved to '{file_path}'")
        return True
    except Exception as e:
        logger.exception(f"Error updating document with edits: {e}")
        return False

def extract_document_structure(file_path):
    """
    Extract document structure for preview.
    Returns a dictionary with paragraphs, tables, headers, and footers.
    """
    try:
        doc = Document(file_path)
        structure = {
            'paragraphs': [],
            'tables': [],
            'headers': [],
            'footers': [],
            'metadata': {
                'total_paragraphs': len(doc.paragraphs),
                'total_tables': len(doc.tables),
            }
        }
        
        # Extract paragraphs
        for idx, para in enumerate(doc.paragraphs):
            para_text = ''.join(run.text for run in para.runs).strip()
            if para_text:
                structure['paragraphs'].append({
                    'index': idx,
                    'text': para_text,
                    'style': para.style.name if para.style else 'Normal'
                })
        
        # Extract tables
        for table_idx, table in enumerate(doc.tables):
            table_data = {
                'index': table_idx,
                'rows': []
            }
            for row_idx, row in enumerate(table.rows):
                row_data = {
                    'index': row_idx,
                    'cells': []
                }
                for cell_idx, cell in enumerate(row.cells):
                    # Extract text from all paragraphs in the cell
                    cell_text_parts = []
                    for para in cell.paragraphs:
                        para_text = ''.join(run.text for run in para.runs).strip()
                        if para_text:
                            cell_text_parts.append(para_text)
                    cell_text = ' '.join(cell_text_parts)
                    row_data['cells'].append({
                        'index': cell_idx,
                        'text': cell_text
                    })
                table_data['rows'].append(row_data)
            structure['tables'].append(table_data)
        
        # Extract headers and footers
        for section_idx, section in enumerate(doc.sections):
            # Headers
            for para in section.header.paragraphs:
                para_text = ''.join(run.text for run in para.runs).strip()
                if para_text:
                    structure['headers'].append({
                        'section': section_idx,
                        'text': para_text
                    })
            
            # Footers
            for para in section.footer.paragraphs:
                para_text = ''.join(run.text for run in para.runs).strip()
                if para_text:
                    structure['footers'].append({
                        'section': section_idx,
                        'text': para_text
                    })
        
        return structure
    except Exception as e:
        logger.exception(f"Error extracting document structure: {e}")
        return None

def transliterate_text(text, target_lang='te', transliteration_api_type='ollama', transliteration_model='llama3.2',
                       transliteration_endpoint='http://localhost:11434/api/generate', transliteration_api_key=''):
    """
    Transliterate English text to target language script (e.g., English to Telugu).
    
    Args:
        text: English text to transliterate
        target_lang: Target language code (e.g., 'te' for Telugu)
        transliteration_api_type: 'ollama' or 'external'
        transliteration_model: Model name for Ollama
        transliteration_endpoint: API endpoint URL
        transliteration_api_key: API key if needed
    """
    try:
        if not text or not text.strip():
            return text
        
        if transliteration_api_type == 'ollama':
            # Build transliteration prompt
            lang_names = {
                'te': 'Telugu',
                'hi': 'Hindi',
                'ta': 'Tamil',
                'kn': 'Kannada',
                'ml': 'Malayalam',
                'mr': 'Marathi',
                'gu': 'Gujarati',
                'bn': 'Bengali'
            }
            lang_name = lang_names.get(target_lang, 'Telugu')
            
            prompt = f"""Transliterate the following English text to {lang_name} script. 
Convert each English word to its phonetic equivalent in {lang_name} script.
Preserve numbers, punctuation, and special characters as they are.
Do not translate the meaning, only convert the script.

Text to transliterate: "{text}"

Return ONLY the transliterated text in {lang_name} script. No explanations, no additional text."""
            
            url = transliteration_endpoint if transliteration_endpoint else 'http://localhost:11434/api/generate'
            payload = {
                'model': transliteration_model,
                'prompt': prompt,
                'stream': False
            }
            
            headers = {}
            if transliteration_api_key:
                headers['Authorization'] = f'Bearer {transliteration_api_key}'
            
            try:
                response = requests.post(url, json=payload, headers=headers, timeout=60)
                
                if response.status_code == 200:
                    result = response.json()
                    transliterated = result.get('response', '').strip()
                    # Clean up any extra text the model might have added
                    lines = transliterated.split('\n')
                    # Take the first line that looks like transliterated text
                    for line in lines:
                        line = line.strip()
                        if line and not line.startswith(('Transliterated', 'Here', 'The', 'Text')):
                            return line
                    return transliterated
                else:
                    logger.error(f"Ollama API error for transliteration: {response.status_code}")
                    return text
            except requests.exceptions.Timeout:
                logger.warning(f"Ollama API timeout for transliteration. Text: '{text[:50]}...'. Consider using a faster model or increasing timeout.")
                return text
            except requests.exceptions.RequestException as e:
                logger.error(f"Ollama API request error for transliteration: {e}")
                return text
        else:
            logger.warning("External transliteration API not implemented yet")
            return text
    except Exception as e:
        logger.exception(f"Error transliterating text: {e}")
        return text

def get_synonyms(word, language='te', context='', synonym_api_type='ollama', synonym_model='llama3.2', 
                 synonym_endpoint='http://localhost:11434/api/generate', synonym_api_key=''):
    """
    Get context-aware synonyms for a word using Ollama or external API.
    Returns synonyms that match the grammatical form and context.
    
    Args:
        word: The word to get synonyms for
        language: Target language code
        context: Surrounding text/paragraph for context-aware synonyms
        synonym_api_type: 'ollama' or 'external'
        synonym_model: Model name for Ollama
        synonym_endpoint: API endpoint URL
        synonym_api_key: API key if needed
    """
    try:
        if synonym_api_type == 'ollama':
            # Build context-aware prompt
            if context:
                prompt = f"""Given the context: "{context}"

Find the word "{word}" in the context above. Provide 5-10 synonyms for "{word}" that:
1. Match the grammatical form (same case, tense, number, gender if applicable)
2. Fit naturally in the context
3. Maintain the same meaning
4. Preserve suffixes, prefixes, and grammatical markers

Return ONLY the synonyms, one per line, in the same grammatical form as "{word}". No explanations, no numbering, just the synonyms."""
            else:
                prompt = f"""Provide 5-10 synonyms for the word "{word}" in {language} language.
The synonyms must:
1. Match the grammatical form of "{word}" (same case, tense, number, gender)
2. Preserve any suffixes, prefixes, or grammatical markers
3. Be in the same grammatical form

Return ONLY the synonyms, one per line. No explanations, no numbering."""
            
            url = synonym_endpoint if synonym_endpoint else 'http://localhost:11434/api/generate'
            payload = {
                'model': synonym_model,
                'prompt': prompt,
                'stream': False
            }
            
            headers = {}
            if synonym_api_key:
                headers['Authorization'] = f'Bearer {synonym_api_key}'
            
            try:
                response = requests.post(url, json=payload, headers=headers, timeout=60)
                
                if response.status_code == 200:
                    result = response.json()
                    synonyms_text = result.get('response', '').strip()
                    # Parse synonyms (one per line, remove numbering if present)
                    synonyms = []
                    for line in synonyms_text.split('\n'):
                        line = line.strip()
                        # Remove common numbering patterns (1., 2., - , •, etc.)
                        line = re.sub(r'^[\d\.\-\•\*\(\)\[\]]+\s*', '', line)
                        if line and line not in synonyms:
                            synonyms.append(line)
                    return synonyms[:10]  # Limit to 10
                else:
                    logger.error(f"Ollama API error: {response.status_code}")
                    return []
            except requests.exceptions.Timeout:
                logger.warning(f"Ollama API timeout for synonyms. Word: '{word}'. Consider using a faster model or increasing timeout.")
                return []
            except requests.exceptions.RequestException as e:
                logger.error(f"Ollama API request error for synonyms: {e}")
                return []
        else:
            # External API (you can customize this)
            logger.warning("External synonym API not implemented yet")
            return []
    except Exception as e:
        logger.exception(f"Error getting synonyms: {e}")
        return []

def main():
    parser = argparse.ArgumentParser(description='Translate a Word document using the Ollama API.')
    parser.add_argument('-m', '--model', type=str, default='llama3.2', help='The model name to use for translation.')
    parser.add_argument('-i', '--input_file', type=str, required=True, help='The input Word document file path.')
    parser.add_argument('-o', '--output_file', type=str, required=True, help='The output Word document file path.')
    parser.add_argument('-t', '--target_lang', type=str, required=True, help='The target language for translation (e.g., en, de, fr).')
    parser.add_argument('-k', '--api_token', type=str, default='', help='Your API token for authentication (optional for local Ollama).')
    parser.add_argument('-s', '--src_lang', type=str, help='The source language (e.g., en, de, fr). If not provided, the script will attempt to detect it.')
    parser.add_argument('-b', '--batch_size', type=int, default=3, help='Number of paragraphs to translate together for context (default: 3).')
    args = parser.parse_args()

    logger.info("Starting translation process with context-aware consistency")
    process_document(args.input_file, args.output_file, args.model, args.target_lang, args.api_token, args.src_lang, args.batch_size)
    logger.info("Translation process completed")

if __name__ == "__main__":
    main()
